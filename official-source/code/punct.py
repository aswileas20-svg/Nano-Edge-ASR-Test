"""Pause-aware bilingual (English + Swahili/Kenyan) Punctuation & Capitalization model (~252k params).

Total shipped system: 9.724M (FastConformer-BPE) + 0.252M (PunctModel) = 9.976M (<10M cap!).
Runs in <1 ms per utterance on 1 CPU thread and uses CTC word-level pause durations when available.

Train (CPU, ~3-4 min):
    python -m asr.v2.punct train [--steps 4000] [--threads 4]

Test:
    python -m asr.v2.punct demo "mimi ni msanii kioo cha jamii you got this"
"""
import argparse
import csv
import glob
import os
import random
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import DEFAULT_MODEL, Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_CKPT = os.path.join(ROOT, 'out', 'punct_v2.pt')

# 0: none, 1: comma, 2: period, 3: question, 4: exclamation
PUNCT_CHARS = ('', ',', '.', '?', '!')
PUNCT_MAP = {',': 1, ';': 1, ':': 1, '.': 2, '?': 3, '!': 4}

# Pause buckets (before next word, in seconds):
# 0 = intra-word, 1 = <0.08s, 2 = 0.08-0.20s, 3 = 0.20-0.40s, 4 = 0.40-0.80s, 5 = >=0.80s, 6 = unknown, 7 = end
N_PAUSE = 8
PAUSE_INTRA, PAUSE_UNK, PAUSE_END = 0, 6, 7


def pause_to_bucket(gap_s: float | None) -> int:
    """Calibrated for CTC spike-to-spike word gaps (normal continuous speech is ~0.15-0.35s)."""
    if gap_s is None:
        return PAUSE_UNK
    if gap_s < 0.35:
        return 1
    if gap_s < 0.60:
        return 2
    if gap_s < 0.90:
        return 3
    if gap_s < 1.30:
        return 4
    return 5


class PunctModel(nn.Module):
    def __init__(self, vocab_size: int = 1025, d_tok: int = 64, d_pause: int = 16, hidden: int = 64, layers: int = 2, drop: float = 0.15):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_tok)
        self.pause_emb = nn.Embedding(N_PAUSE, d_pause)
        self.gru = nn.GRU(
            d_tok + d_pause, hidden, num_layers=layers,
            batch_first=True, bidirectional=True, dropout=drop if layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(drop)
        self.punct_head = nn.Linear(hidden * 2, len(PUNCT_CHARS))
        self.case_head = nn.Linear(hidden * 2, 2)

    def forward(self, ids, pauses):
        x = torch.cat([self.tok_emb(ids), self.pause_emb(pauses)], dim=-1)
        h, _ = self.gru(x)
        h = self.drop(h)
        return self.punct_head(h), self.case_head(h)


def _extract_word_labels(sentence: str):
    """Parse naturally punctuated & cased text -> list of (lower_word, punct_id, cap_id)."""
    s = sentence.replace('’', "'").replace('‘', "'").replace('—', ', ').replace('–', ', ')
    s = re.sub(r'[“”"()\[\]{}]', ' ', s)
    out = []
    for raw in s.split():
        m = re.match(r"^[^A-Za-z']*([A-Za-z][A-Za-z']*)([,;:.?!]*)$", raw)
        if not m:
            continue
        word, punc_str = m.group(1), m.group(2)
        w_low = word.lower().strip("'")
        if not w_low:
            continue
        cap = 1 if word[0].isupper() else 0
        p = 0
        for ch in punc_str:
            if ch in PUNCT_MAP:
                p = PUNCT_MAP[ch]
                break
        out.append((w_low, p, cap))
    return out


def _encode_example(words_lbl, tok: Tokenizer, rng: random.Random, simulate_pauses: bool = True):
    """Convert [(word, punct, cap)] -> (tok_ids, pause_ids, punct_targets, case_targets, word_end_mask, word_start_mask)."""
    ids, pauses, p_tgt, c_tgt = [], [], [], []
    n_w = len(words_lbl)
    for wi, (w, p, cap) in enumerate(words_lbl):
        w_ids = tok.encode(w)
        if not w_ids:
            continue
        is_last = (wi == n_w - 1)
        # Simulated pause bucket after this word
        if not simulate_pauses or rng.random() < 0.30:
            pb = PAUSE_END if is_last else PAUSE_UNK
        elif is_last:
            pb = PAUSE_END
        elif p in (2, 3, 4):  # . ? !
            pb = rng.choices([3, 4, 5, 2], weights=[0.25, 0.40, 0.25, 0.10])[0]
        elif p == 1:  # ,
            pb = rng.choices([2, 3, 1, 4], weights=[0.40, 0.35, 0.15, 0.10])[0]
        else:
            pb = rng.choices([1, 2, 3], weights=[0.78, 0.18, 0.04])[0]

        for j, tid in enumerate(w_ids):
            ids.append(tid)
            is_first_sub = (j == 0)
            is_last_sub = (j == len(w_ids) - 1)
            pauses.append(pb if is_last_sub else PAUSE_INTRA)
            p_tgt.append(p if is_last_sub else -100)
            c_tgt.append(cap if is_first_sub else -100)
    return ids, pauses, p_tgt, c_tgt


def _load_corpora():
    en_sents, sw_sents = [], []
    g_path = os.path.join(ROOT, 'data', 'gutenberg_tts.txt')
    if os.path.exists(g_path):
        with open(g_path) as f:
            for line in f:
                s = line.strip()
                if len(s.split()) >= 4:
                    en_sents.append(s)

    cv_path = os.path.join(ROOT, 'sw_data', 'common_voice_17_0', 'transcript', 'sw', 'train.tsv')
    if os.path.exists(cv_path):
        with open(cv_path) as f:
            for r in csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE):
                s = r.get('sentence', '').strip()
                if len(s.split()) >= 4:
                    sw_sents.append(s)

    wiki_files = glob.glob(os.path.join(ROOT, 'sw_data', 'raw', 'wiki', '20231101.sw', '*.parquet'))
    if wiki_files:
        import pyarrow.parquet as pq
        for doc in pq.read_table(wiki_files[0], columns=['text']).column('text').to_pylist():
            for s in re.split(r'\n+', doc):
                s = s.strip()
                if 6 <= len(s.split()) <= 80:
                    sw_sents.append(s)

    print(f'Loaded punctuated text: {len(en_sents):,} EN + {len(sw_sents):,} SW sentences', flush=True)
    return en_sents, sw_sents


def train(out_path: str = DEFAULT_CKPT, steps: int = 4000, batch_size: int = 32, threads: int = 4, lr: float = 3e-3):
    torch.set_num_threads(threads)
    tok = Tokenizer(DEFAULT_MODEL)
    en_sents, sw_sents = _load_corpora()
    rng = random.Random(42)
    rng.shuffle(en_sents)
    rng.shuffle(sw_sents)

    # Hold out 500 EN + 500 SW for validation
    val_en, tr_en = en_sents[:500], en_sents[500:]
    val_sw, tr_sw = sw_sents[:500], sw_sents[500:]

    model = PunctModel(vocab_size=tok.vocab_size)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'PunctModel params={n_params:,} ({n_params/1e6:.3f}M) | CPU threads={threads}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    # Balanced weights: avoid comma spam while keeping sentence-end (. ?) recall strong
    p_weights = torch.tensor([1.0, 1.1, 1.5, 2.5, 1.5])

    def sample_paragraph(en_pool, sw_pool):
        # 45% EN, 35% SW, 20% code-switched multi-sentence
        r = rng.random()
        k = rng.randint(1, 3)
        if r < 0.45:
            text = ' '.join(rng.choice(en_pool) for _ in range(k))
        elif r < 0.80:
            text = ' '.join(rng.choice(sw_pool) for _ in range(k))
        else:
            parts = [rng.choice(en_pool if i % 2 == 0 else sw_pool) for i in range(rng.randint(2, 4))]
            text = ' '.join(parts)
        return _extract_word_labels(text)[:120]

    def make_batch(en_pool, sw_pool, bs):
        exs = []
        while len(exs) < bs:
            wl = sample_paragraph(en_pool, sw_pool)
            if len(wl) < 3:
                continue
            ex = _encode_example(wl, tok, rng, simulate_pauses=True)
            if 4 <= len(ex[0]) <= 220:
                exs.append(ex)
        max_l = max(len(e[0]) for e in exs)
        ids = torch.zeros(bs, max_l, dtype=torch.long)
        pauses = torch.full((bs, max_l), PAUSE_INTRA, dtype=torch.long)
        p_tgt = torch.full((bs, max_l), -100, dtype=torch.long)
        c_tgt = torch.full((bs, max_l), -100, dtype=torch.long)
        for i, (ti, pi, pt, ct) in enumerate(exs):
            L = len(ti)
            ids[i, :L] = torch.tensor(ti)
            pauses[i, :L] = torch.tensor(pi)
            p_tgt[i, :L] = torch.tensor(pt)
            c_tgt[i, :L] = torch.tensor(ct)
        return ids, pauses, p_tgt, c_tgt

    def eval_val():
        model.eval()
        p_tp = p_fp = p_fn = c_tp = c_fp = c_fn = 0
        with torch.no_grad():
            for _ in range(16):
                ids, pauses, p_tgt, c_tgt = make_batch(val_en, val_sw, 32)
                pl, cl = model(ids, pauses)
                pp, cp = pl.argmax(-1), cl.argmax(-1)
                pm = p_tgt != -100
                p_tp += int(((pp == p_tgt) & (p_tgt > 0) & pm).sum())
                p_fp += int(((pp != p_tgt) & (pp > 0) & pm).sum())
                p_fn += int(((pp != p_tgt) & (p_tgt > 0) & pm).sum())
                cm = c_tgt != -100
                c_tp += int(((cp == 1) & (c_tgt == 1) & cm).sum())
                c_fp += int(((cp == 1) & (c_tgt == 0) & cm).sum())
                c_fn += int(((cp == 0) & (c_tgt == 1) & cm).sum())
        pf1 = 2 * p_tp / max(1, 2 * p_tp + p_fp + p_fn)
        cf1 = 2 * c_tp / max(1, 2 * c_tp + c_fp + c_fn)
        model.train()
        return round(pf1, 4), round(cf1, 4)

    t0 = time.time()
    loss_acc = 0.0
    model.train()
    for step in range(1, steps + 1):
        # Cosine LR
        cur_lr = lr * 0.5 * (1.0 + np.cos(np.pi * step / steps))
        for pg in opt.param_groups:
            pg['lr'] = cur_lr

        ids, pauses, p_tgt, c_tgt = make_batch(tr_en, tr_sw, batch_size)
        opt.zero_grad(set_to_none=True)
        pl, cl = model(ids, pauses)
        loss = (
            F.cross_entropy(pl.view(-1, len(PUNCT_CHARS)), p_tgt.view(-1), weight=p_weights, ignore_index=-100)
            + F.cross_entropy(cl.view(-1, 2), c_tgt.view(-1), ignore_index=-100)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        loss_acc += float(loss.detach())

        if step % 500 == 0:
            pf1, cf1 = eval_val()
            print(f'step {step:4d}/{steps}: loss={loss_acc/500:.4f} punct_F1={pf1:.4f} case_F1={cf1:.4f} ({time.time()-t0:.1f}s)', flush=True)
            loss_acc, t0 = 0.0, time.time()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save({'model': model.state_dict(), 'tok': DEFAULT_MODEL, 'vocab_size': tok.vocab_size}, out_path)
    print(f'Saved {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)', flush=True)


class Punctuator:
    def __init__(self, ckpt: str = DEFAULT_CKPT):
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        self.tok = Tokenizer(ck.get('tok', DEFAULT_MODEL))
        self.model = PunctModel(vocab_size=ck.get('vocab_size', self.tok.vocab_size)).eval()
        self.model.load_state_dict(ck['model'])

    @torch.no_grad()
    def punctuate_words(self, words: list[dict]) -> str:
        """words: list of {'word': str, 'start': float, 'end': float} -> punctuated, cased string."""
        if not words:
            return ''
        ids, pauses, w_starts, w_ends = [], [], [], []
        n_w = len(words)
        for i, w in enumerate(words):
            w_ids = self.tok.encode(w['word'])
            if not w_ids:
                continue
            gap = (words[i + 1]['start'] - w['end']) if (i + 1 < n_w and 'start' in words[i + 1] and 'end' in w) else None
            pb = PAUSE_END if i == n_w - 1 else pause_to_bucket(gap)
            w_starts.append((len(ids), w['word']))
            for j, tid in enumerate(w_ids):
                ids.append(tid)
                pauses.append(pb if j == len(w_ids) - 1 else PAUSE_INTRA)
            w_ends.append(len(ids) - 1)
        if not ids:
            return ''
        pl, cl = self.model(torch.tensor([ids]), torch.tensor([pauses]))
        p_probs = pl[0].softmax(-1)
        c_probs = cl[0].softmax(-1)[:, 1].tolist()

        out = []
        cap_next = True
        for (si, raw_w), ei in zip(w_starts, w_ends):
            w = raw_w
            if w == 'i' or w.startswith("i'"):
                w = 'I' + w[1:]
            elif cap_next or c_probs[si] >= 0.75:
                w = w[0].upper() + w[1:]
            pr = p_probs[ei].tolist()
            p_id = int(np.argmax(pr))
            # Suppress low-confidence commas so spoken transcripts stay clean
            if p_id == 1 and pr[1] < 0.55:
                p_id = 0
            p_ch = PUNCT_CHARS[p_id]
            out.append(w + p_ch)
            cap_next = p_id in (2, 3, 4)
        res = ' '.join(out)
        if res and res[-1] not in '.?!':
            res += '.'
        return res

    def punctuate_text(self, text: str) -> str:
        return self.punctuate_words([{'word': w} for w in text.split()])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    pt = sub.add_parser('train')
    pt.add_argument('--steps', type=int, default=4000)
    pt.add_argument('--threads', type=int, default=4)
    pt.add_argument('--out', default=DEFAULT_CKPT)
    pd = sub.add_parser('demo')
    pd.add_argument('text')
    pd.add_argument('--ckpt', default=DEFAULT_CKPT)
    a = ap.parse_args()
    if a.cmd == 'train':
        train(out_path=a.out, steps=a.steps, threads=a.threads)
    else:
        print(Punctuator(a.ckpt).punctuate_text(a.text))
