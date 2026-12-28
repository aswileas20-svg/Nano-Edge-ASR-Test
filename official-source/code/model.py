"""nano-edge-asr v2: FastConformer-BPE (<10M params).

Key upgrades over v1:
- 4x depthwise-separable Conv2d subsampling (100 fps -> 25 fps) for frequency-translation invariance and 1.8x lower attention cost
- Rotary Position Embeddings (RoPE) + fused SDPA (generalizes to arbitrary audio lengths; ready for chunked streaming)
- Wider, balanced Conformer backbone (12 x d=192 vs skinny 20 x d=144)
- Self-conditioned intermediate CTC over shared English + Kenyan Swahili/Sheng BPE-1024 vocabulary
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


def collapse(ids):
    """CTC greedy path -> token ids (repeats merged, blanks dropped)."""
    out, prev = [], 0
    for i in ids:
        if i != prev and i != 0:
            out.append(i)
        prev = i
    return out


class Frontend(nn.Module):
    """16 kHz audio -> per-utterance-normalised 80-band log-mel at 100 frames/s."""

    def __init__(self):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            16000, n_fft=400, win_length=400, hop_length=160, n_mels=80
        )

    def forward(self, wav, lengths):
        x = torch.log(self.mel(wav) + 1e-6)  # (B, 80, T)
        n = (lengths // 160 + 1).clamp(max=x.shape[-1])
        mask = (torch.arange(x.shape[-1], device=x.device)[None] < n[:, None]).unsqueeze(1)
        cnt = n[:, None, None].clamp(min=1)
        mu = (x * mask).sum(-1, keepdim=True) / cnt
        sd = (((x - mu) ** 2 * mask).sum(-1, keepdim=True) / cnt).sqrt() + 1e-5
        return ((x - mu) / sd) * mask, n


class Subsampling4x(nn.Module):
    """FastConformer-style 4x depthwise-separable Conv2d subsampling: (B, 80, T) -> (B, T/4, d)."""

    def __init__(self, d: int, c_sub: int = 64, drop: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c_sub, kernel_size=3, stride=2, padding=1)
        self.dw2 = nn.Conv2d(c_sub, c_sub, kernel_size=3, stride=2, padding=1, groups=c_sub)
        self.pw2 = nn.Conv2d(c_sub, c_sub, kernel_size=1)
        self.proj = nn.Linear(c_sub * 20, d)
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)

    def forward(self, mel, n):
        # mel: (B, 80, T) -> (B, 1, 80, T)
        x = F.silu(self.conv1(mel.unsqueeze(1)))
        x = F.silu(self.pw2(self.dw2(x)))  # (B, c_sub, 20, T4)
        B, C, F_dim, T4 = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B, T4, C * F_dim)
        x = self.drop(self.ln(self.proj(x)))
        n4 = (((n + 1) // 2) + 1) // 2
        n4 = n4.clamp(min=1, max=T4)
        return x, n4


def _apply_rope(x, cos, sin):
    # x: (B, H, T, D), cos/sin: (1, 1, T, D//2)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class RoPEAttention(nn.Module):
    def __init__(self, d: int, heads: int, drop: float = 0.1):
        super().__init__()
        assert d % heads == 0 and (d // heads) % 2 == 0
        self.heads = heads
        self.hd = d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop_p = drop

    def forward(self, x, cos, sin, attn_mask=None):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.drop_p if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class ConvModule(nn.Module):
    def __init__(self, d: int, k: int = 9, causal: bool = False):
        super().__init__()
        self.causal = causal
        self.k = k
        self.ln = nn.LayerNorm(d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(d, d, k, padding=0 if causal else k // 2, groups=d)
        self.gn = nn.GroupNorm(1, d)
        self.pw2 = nn.Linear(d, d)

    def forward(self, x, mask):
        y = F.glu(self.pw1(self.ln(x)), -1).masked_fill(~mask[..., None], 0)
        y = y.transpose(1, 2)
        if self.causal:
            y = F.pad(y, (self.k - 1, 0))
        y = F.silu(self.gn(self.dw(y))).transpose(1, 2)
        return self.pw2(y)


class ConformerBlock(nn.Module):
    def __init__(self, d: int, heads: int, ff: int, k: int, drop: float, causal: bool = False, gated: bool = False):
        super().__init__()
        self.g = nn.Parameter(torch.zeros(())) if gated else None
        self.ff1 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff), nn.SiLU(), nn.Dropout(drop), nn.Linear(ff, d))
        self.ff2 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff), nn.SiLU(), nn.Dropout(drop), nn.Linear(ff, d))
        self.ln_att = nn.LayerNorm(d)
        self.att = RoPEAttention(d, heads, drop)
        self.conv = ConvModule(d, k, causal=causal)
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask, cos, sin, attn_mask):
        x0 = x
        x = x + 0.5 * self.drop(self.ff1(x))
        x = x + self.drop(self.att(self.ln_att(x), cos, sin, attn_mask))
        x = x + self.drop(self.conv(x, mask))
        x = x + 0.5 * self.drop(self.ff2(x))
        return x if self.g is None else x0 + self.g * (x - x0)


class AEDBlock(nn.Module):
    """Pre-LN Transformer Decoder block with RoPE causal self-attention and encoder cross-attention."""

    def __init__(self, d: int, heads: int, ff: int, drop: float = 0.1):
        super().__init__()
        assert d % heads == 0 and (d // heads) % 2 == 0
        self.heads = heads
        self.hd = d // heads
        self.drop_p = drop
        self.ln1 = nn.LayerNorm(d)
        self.sa_qkv = nn.Linear(d, 3 * d)
        self.sa_out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ca_q = nn.Linear(d, d)
        self.ca_kv = nn.Linear(d, 2 * d)
        self.ca_out = nn.Linear(d, d)
        self.ln3 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.SiLU(), nn.Dropout(drop), nn.Linear(ff, d))
        self.drop = nn.Dropout(drop)

    def forward(self, y, enc, enc_mask, cos, sin):
        B, L, D = y.shape
        # 1. Causal RoPE self-attention
        h = self.ln1(y)
        qkv = self.sa_qkv(h).reshape(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = _apply_rope(qkv[0], cos, sin), _apply_rope(qkv[1], cos, sin), qkv[2]
        sa = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop_p if self.training else 0.0)
        y = y + self.drop(self.sa_out(sa.transpose(1, 2).reshape(B, L, D)))

        # 2. Cross-attention to encoder outputs
        h = self.ln2(y)
        T = enc.shape[1]
        cq = self.ca_q(h).reshape(B, L, self.heads, self.hd).transpose(1, 2)
        ckv = self.ca_kv(enc).reshape(B, T, 2, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        ca = F.scaled_dot_product_attention(
            cq, ckv[0], ckv[1],
            attn_mask=enc_mask[:, None, None, :],
            dropout_p=self.drop_p if self.training else 0.0,
        )
        y = y + self.drop(self.ca_out(ca.transpose(1, 2).reshape(B, L, D)))

        # 3. Feed-forward
        y = y + self.drop(self.ff(self.ln3(y)))
        return y


class AEDDecoder(nn.Module):
    """Lightweight tied-embedding Transformer decoder (~0.44M params) for hybrid CTC+AED training & N-best rescoring."""

    def __init__(self, d_enc: int, d: int = 112, layers: int = 2, heads: int = 4, ff: int = 224, n_out: int = 1025, drop: float = 0.1):
        super().__init__()
        self.d = d
        self.hd = d // heads
        self.pad_id = 0
        self.bos_id = n_out
        self.eos_id = n_out + 1
        self.vocab = n_out + 2
        self.enc_proj = nn.Linear(d_enc, d)
        self.emb = nn.Embedding(self.vocab, d, padding_idx=0)
        nn.init.normal_(self.emb.weight, mean=0.0, std=d ** -0.5)
        with torch.no_grad():
            self.emb.weight[0].zero_()
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList(AEDBlock(d, heads, ff, drop) for _ in range(layers))
        self.ln_out = nn.LayerNorm(d)
        self.out_bias = nn.Parameter(torch.zeros(self.vocab))
        self.register_buffer('_inv_freq', 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2).float() / self.hd)), persistent=False)

    def _rope(self, L: int, device, dtype):
        t = torch.arange(L, device=device, dtype=self._inv_freq.dtype)
        freqs = torch.outer(t, self._inv_freq)
        return freqs.cos().to(dtype)[None, None], freqs.sin().to(dtype)[None, None]

    def forward(self, y_in, enc_x, enc_mask):
        enc = self.enc_proj(enc_x)
        h = self.drop(self.emb(y_in) * (self.d ** 0.5))
        cos, sin = self._rope(y_in.shape[1], y_in.device, h.dtype)
        for blk in self.blocks:
            h = blk(h, enc, enc_mask, cos, sin)
        return F.linear(self.ln_out(h), self.emb.weight, self.out_bias)

    def loss(self, enc_x, enc_mask, y_flat, yl, label_smoothing: float = 0.1):
        """Compute teacher-forced autoregressive cross-entropy loss from concatenated CTC targets (y_flat, yl)."""
        B = len(yl)
        max_l = int(yl.max().item()) + 1  # +1 for BOS / EOS
        y_in = torch.zeros(B, max_l, dtype=torch.long, device=enc_x.device)
        y_tgt = torch.full((B, max_l), -100, dtype=torch.long, device=enc_x.device)
        off = 0
        y_cpu = y_flat.tolist()
        for i, L in enumerate(yl.tolist()):
            seq = y_cpu[off:off + L]
            off += L
            y_in[i, 0] = self.bos_id
            if L > 0:
                t = torch.tensor(seq, dtype=torch.long, device=enc_x.device)
                y_in[i, 1:1 + L] = t
                y_tgt[i, :L] = t
            y_tgt[i, L] = self.eos_id
        logits = self.forward(y_in, enc_x, enc_mask)
        return F.cross_entropy(logits.reshape(-1, self.vocab), y_tgt.reshape(-1), ignore_index=-100, label_smoothing=label_smoothing)

    @torch.no_grad()
    def score_candidates(self, enc_x, enc_mask, cand_ids: list[list[int]]) -> list[float]:
        """Score N candidate BPE ID sequences in one parallel teacher-forced pass (returns total log-prob per candidate)."""
        if not cand_ids:
            return []
        N = len(cand_ids)
        max_l = max(len(c) for c in cand_ids) + 1
        dev = enc_x.device
        y_in = torch.zeros(N, max_l, dtype=torch.long, device=dev)
        y_tgt = torch.zeros(N, max_l, dtype=torch.long, device=dev)
        y_mask = torch.zeros(N, max_l, dtype=torch.bool, device=dev)
        for i, seq in enumerate(cand_ids):
            L = len(seq)
            y_in[i, 0] = self.bos_id
            if L > 0:
                t = torch.tensor(seq, dtype=torch.long, device=dev)
                y_in[i, 1:1 + L] = t
                y_tgt[i, :L] = t
            y_tgt[i, L] = self.eos_id
            y_mask[i, :L + 1] = True
        enc_rep = enc_x.expand(N, -1, -1)
        mask_rep = enc_mask.expand(N, -1)
        lp = self.forward(y_in, enc_rep, mask_rep).log_softmax(-1)
        tok_lp = lp.gather(-1, y_tgt.unsqueeze(-1)).squeeze(-1)
        scores = (tok_lp * y_mask).sum(-1)
        return scores.float().cpu().tolist()


class FastConformerCTC(nn.Module):
    """FastConformer-BPE CTC (+ optional lightweight AED decoder) model (<10.4M params)."""

    def __init__(
        self,
        d: int = 192,
        layers: int = 12,
        heads: int = 4,
        ff: int = 640,
        kernel: int = 9,
        c_sub: int = 64,
        drop: float = 0.1,
        inter: tuple = (4, 8),
        n_out: int = 1025,
        causal: bool = False,
        gated: tuple = (),
        aed_d: int = 0,
        aed_layers: int = 2,
        aed_heads: int = 4,
        aed_ff: int = 224,
        loop_start: int = 0,
        loop_end: int = 0,
        loops: int = 1,
    ):
        super().__init__()
        self.d = d
        self.hd = d // heads
        self.inter = tuple(inter)
        self.causal = causal
        self.loop_start = loop_start
        self.loop_end = loop_end
        self.loops = loops
        self.front = Frontend()
        self.sub = Subsampling4x(d, c_sub=c_sub, drop=drop)
        self.blocks = nn.ModuleList(
            ConformerBlock(d, heads, ff, kernel, drop, causal=causal, gated=(i in gated))
            for i in range(layers)
        )
        if loops > 1 and loop_end > loop_start:
            r = min(64, d // 2)
            # Share loop_ln & loop_inj across passes (only 192 extra params per additional loop!)
            self.loop_ln = nn.ModuleList([nn.LayerNorm(d)])
            self.loop_inj = nn.ModuleList([
                nn.Sequential(nn.Linear(d, r, bias=False), nn.Linear(r, d, bias=False))
            ])
            nn.init.zeros_(self.loop_inj[0][1].weight)
            self.loop_gate = nn.ParameterList(nn.Parameter(torch.zeros(d)) for _ in range(loops - 1))
        self.ln_out = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_out)
        if self.inter:
            self.back = nn.Linear(n_out, d)
        self.aed = AEDDecoder(d, aed_d, aed_layers, aed_heads, aed_ff, n_out, drop) if aed_d > 0 else None
        self.register_buffer('_inv_freq', 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2).float() / self.hd)), persistent=False)

    def _rope(self, T: int, device, dtype):
        t = torch.arange(T, device=device, dtype=self._inv_freq.dtype)
        freqs = torch.outer(t, self._inv_freq)  # (T, hd//2)
        cos = freqs.cos().to(dtype)[None, None]
        sin = freqs.sin().to(dtype)[None, None]
        return cos, sin

    def _build_attn_mask(self, mask, T: int, chunk_frames: int = 0, left_chunks: int = 0):
        """Returns boolean SDPA mask (True = attend) of shape (B, 1, 1, T) or (B, 1, T, T)."""
        key_ok = mask[:, None, None, :]  # (B, 1, 1, T)
        if chunk_frames <= 0:
            return key_ok
        idx = torch.arange(T, device=mask.device)
        q_chunk = idx // chunk_frames
        k_chunk = idx // chunk_frames
        # Each query attends to its own chunk + left_chunks previous chunks
        chunk_ok = (k_chunk[None, :] <= q_chunk[:, None])
        if left_chunks > 0:
            chunk_ok = chunk_ok & (k_chunk[None, :] >= (q_chunk[:, None] - left_chunks))
        return key_ok & chunk_ok[None, None, :, :]

    def features(self, mel, n, chunk_frames: int = 0, left_chunks: int = 0, n_loops: int = 0):
        x, n4 = self.sub(mel, n)
        B, T4, _ = x.shape
        mask = torch.arange(T4, device=x.device)[None] < n4[:, None]
        cos, sin = self._rope(T4, x.device, x.dtype)
        attn_mask = self._build_attn_mask(mask, T4, chunk_frames=chunk_frames, left_chunks=left_chunks)
        mid = []
        eff_loops = n_loops if n_loops > 0 else self.loops
        x_anchor = None
        for k, blk in enumerate(self.blocks):
            if eff_loops > 1 and k == self.loop_start:
                x_anchor = x
            x = blk(x, mask, cos, sin, attn_mask)
            if eff_loops > 1 and (k + 1) == self.loop_end:
                for p in range(eff_loops - 1):
                    g_idx = min(p, len(self.loop_gate) - 1)
                    i_idx = min(p, len(self.loop_inj) - 1)
                    h = x + self.loop_inj[i_idx](self.loop_ln[i_idx](x_anchor))
                    for j in range(self.loop_start, self.loop_end):
                        h = self.blocks[j](h, mask, cos, sin, attn_mask)
                    x = x + self.loop_gate[g_idx] * (h - x)
            if (k + 1) in self.inter:
                lp = self.head(self.ln_out(x)).log_softmax(-1)
                mid.append(lp)
                x = x + self.back(lp.exp())
        return self.ln_out(x), n4, mask, mid

    def forward(self, wav, lengths, spec_aug=None, with_mid=False, with_enc=False, chunk_frames: int = 0, left_chunks: int = 0):
        mel, n = self.front(wav, lengths)
        if spec_aug is not None:
            mel = spec_aug(mel)
        x, n4, mask, mid = self.features(mel, n, chunk_frames=chunk_frames, left_chunks=left_chunks)
        lp = self.head(x).log_softmax(-1)
        if with_enc:
            return (lp, n4, mid, x, mask) if with_mid else (lp, n4, x, mask)
        return (lp, n4, mid) if with_mid else (lp, n4)


def params(m):
    return sum(p.numel() for p in m.parameters())
