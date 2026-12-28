"""Entropy-Gated Adaptive Recurrent-Depth Inference for Nano-Edge-ASR-10M.

Runs blocks[4:8] dynamically (1, 2, or 3 passes) per utterance/segment based on
mean CTC frame entropy after Loop 1:
  - Low entropy  (H < t1): exit at Loop 1 (12 layers, fastest ~300x RT)
  - Mid entropy  (t1 <= H < t2): run Loop 2 (16 layers)
  - High entropy (H >= t2): run Loop 3 (20 layers, max accuracy on noisy/far-field/CS)

Usage:
    python -m asr.v2.adaptive out/V2_R10_2kh/best_ema.pt --t1 0.18 --t2 0.35
"""
import argparse
import time

import jiwer
import numpy as np
import torch

from .corpus import Corpus
from .model import FastConformerCTC, collapse
from .tokenizer import DEFAULT_MODEL, Tokenizer


@torch.no_grad()
def forward_adaptive(model: FastConformerCTC, wav: torch.Tensor, length: torch.Tensor, t1: float = 0.18, t2: float = 0.35):
    """Run 1, 2, or 3 recurrent passes based on active-frame CTC entropy after Loop 1."""
    mel, nm = model.front(wav, length)
    x, n4 = model.sub(mel, nm)
    B, T4, _ = x.shape
    assert B == 1, 'forward_adaptive operates per-utterance (B=1)'
    mask = torch.arange(T4, device=x.device)[None] < n4[:, None]
    cos, sin = model._rope(T4, x.device, x.dtype)
    attn_mask = model._build_attn_mask(mask, T4)

    # 1. Pre-loop stem blocks [0 .. loop_start)
    for k in range(model.loop_start):
        x = model.blocks[k](x, mask, cos, sin, attn_mask)
        if (k + 1) in model.inter:
            lp = model.head(model.ln_out(x)).log_softmax(-1)
            x = x + model.back(lp.exp())

    x_anchor = x

    # 2. Pass 1 through [loop_start .. loop_end)
    for k in range(model.loop_start, model.loop_end):
        x = model.blocks[k](x, mask, cos, sin, attn_mask)

    # Probe CTC entropy at end of Pass 1 (zero extra params — reuses self.head!)
    lp_probe = model.head(model.ln_out(x[:, :n4[0]])).log_softmax(-1)
    p_probe = lp_probe.exp()
    ent = float(-(p_probe * lp_probe).sum(-1).mean().item())

    # Decide how many total loops to run (1, 2, or 3)
    max_loops = max(1, model.loops)
    if ent < t1 or max_loops == 1:
        used_loops = 1
    elif ent < t2 or max_loops == 2:
        used_loops = 2
    else:
        used_loops = max_loops

    # 3. Extra recurrent passes (if triggered)
    for p in range(used_loops - 1):
        g_idx = min(p, len(model.loop_gate) - 1)
        i_idx = min(p, len(model.loop_inj) - 1)
        h = x + model.loop_inj[i_idx](model.loop_ln[i_idx](x_anchor))
        for j in range(model.loop_start, model.loop_end):
            h = model.blocks[j](h, mask, cos, sin, attn_mask)
        x = x + model.loop_gate[g_idx] * (h - x)

    if model.loop_end in model.inter:
        lp = model.head(model.ln_out(x)).log_softmax(-1)
        x = x + model.back(lp.exp())

    # 4. Post-loop blocks [loop_end .. layers)
    for k in range(model.loop_end, len(model.blocks)):
        x = model.blocks[k](x, mask, cos, sin, attn_mask)
        if (k + 1) in model.inter:
            lp = model.head(model.ln_out(x)).log_softmax(-1)
            x = x + model.back(lp.exp())

    enc = model.ln_out(x)
    lp_out = model.head(enc).log_softmax(-1)
    return lp_out, n4, enc, mask, used_loops, ent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('--n', type=int, default=150)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--t1', type=float, default=0.22)
    ap.add_argument('--t2', type=float, default=0.45)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    from transformers import WhisperTokenizer
    norm = WhisperTokenizer.from_pretrained('openai/whisper-tiny').normalize

    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    tok = Tokenizer(ck.get('tok', DEFAULT_MODEL))
    model = FastConformerCTC(**ck['cfg']).eval()
    model.load_state_dict(ck['model'])

    sets = ['ls_test_clean', 'ami_test', 'sw_obinna2_dev']
    print(f'Benchmarking Entropy-Gated Adaptive Looping on {a.ckpt} (t1={a.t1}, t2={a.t2}, {a.threads} CPU threads)')
    print(f'{"Mode":18s} | {"ls_clean":>8s} | {"ami_test":>8s} | {"sw_ke":>8s} | {"avg_loop":>8s} | {"CPU RTF":>8s}')
    print('-' * 74)

    for mode, t1, t2 in [
        ('Fixed Loop 1', 1e9, 1e9),
        ('Fixed Loop 2', -1.0, 1e9),
        ('Fixed Loop 3', -1.0, -1.0),
        (f'Adaptive({a.t1},{a.t2})', a.t1, a.t2),
    ]:
        wers, loops_all, t_tot, s_tot = [], [], 0.0, 0.0
        for name in sets:
            c = Corpus([name], max_sec=20)
            idxs = [int(i) for i in np.random.default_rng(1).permutation(len(c.rows))[:a.n]]
            refs, hyps = [], []
            for i in idxs:
                w = c.wav(i)
                x = torch.from_numpy(w)[None]
                ln = torch.tensor([len(w)])
                t0 = time.time()
                lp, n4, _, _, ul, _ = forward_adaptive(model, x, ln, t1=t1, t2=t2)
                t_tot += time.time() - t0
                s_tot += len(w) / 16000.0
                loops_all.append(ul)
                hyps.append(norm(tok.decode(collapse(lp[0, :n4[0]].argmax(-1).tolist()))))
                refs.append(norm(c.rows[i]['text']))
            wers.append(jiwer.wer(refs, hyps))
        print(f'{mode:18s} | {wers[0]:8.4f} | {wers[1]:8.4f} | {wers[2]:8.4f} | {np.mean(loops_all):8.2f} | {t_tot/s_tot:8.5f}')


if __name__ == '__main__':
    main()
