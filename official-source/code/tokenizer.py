"""Balanced English + Kenyan Swahili/Sheng BPE tokenizer for CTC (id 0 = CTC blank).

Build:
    python -m asr.v2.tokenizer [--vocab 1024] [--out data/bpe1024]
"""
import argparse
import json
import os
import re
import tempfile

import sentencepiece as spm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PREP = os.path.join(ROOT, 'data', 'prep')
DEFAULT_MODEL = os.path.join(ROOT, 'data', 'bpe1024.model')

_CLEAN_RE = re.compile(r"[^a-z0-9'\s]+")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, keep ASCII letters/digits/internal apostrophes, collapse spaces."""
    s = text.lower().replace('’', "'").replace('‘', "'").replace('-', ' ')
    s = _CLEAN_RE.sub(' ', s)
    # Strip leading/trailing apostrophes on tokens while keeping contractions (don't, ng'ombe)
    words = [w.strip("'") for w in s.split()]
    return _SPACE_RE.sub(' ', ' '.join(w for w in words if w)).strip()


class Tokenizer:
    """SentencePiece BPE wrapper with CTC blank at id 0 (pieces are shifted by +1)."""

    def __init__(self, model_path: str = DEFAULT_MODEL):
        self.model_path = model_path
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)
        self.n_pieces = self.sp.get_piece_size()
        self.vocab_size = self.n_pieces + 1  # 0 = CTC blank

    def encode(self, text: str) -> list[int]:
        s = normalize_text(text)
        if not s:
            return []
        return [i + 1 for i in self.sp.encode(s, out_type=int)]

    def decode(self, ids: list[int]) -> str:
        piece_ids = [int(i) - 1 for i in ids if 0 < int(i) <= self.n_pieces]
        if not piece_ids:
            return ''
        return self.sp.decode(piece_ids).strip()

    def pieces(self, text: str) -> list[str]:
        return self.sp.encode(normalize_text(text), out_type=str)

    def ctc_labels(self) -> list[str]:
        """Labels list for pyctcdecode: index 0 is '' (blank), 1..N are SP pieces."""
        return [''] + [self.sp.id_to_piece(i) for i in range(self.n_pieces)]


def _read_jsonl_texts(name: str) -> list[str]:
    path = os.path.join(PREP, f'{name}.jsonl')
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            t = normalize_text(json.loads(line).get('text', ''))
            if t:
                out.append(t)
    return out


def train_tokenizer(out_prefix: str, vocab_size: int = 1024):
    en_lines = _read_jsonl_texts('ls_train_clean_100')
    lm_path = os.path.join(ROOT, 'data', 'lm_400k.txt')
    if os.path.exists(lm_path):
        with open(lm_path) as f:
            for k, line in enumerate(f):
                if k >= 100000:
                    break
                t = normalize_text(line)
                if t:
                    en_lines.append(t)

    sw_corpora = [
        'sw_broadcast_all',
        'sw_cv_train',
        'sw_fleurs_train',
        'sw_kenspeech_train',
        'sw_waxal_train',
        'sw_yodas_teacher',
        'sw_obinna2_train',
    ]
    sw_lines = []
    for name in sw_corpora:
        lines = _read_jsonl_texts(name)
        # Upweight conversational code-switched corpora so Sheng/mixed morphemes are well represented
        mult = 3 if name in ('sw_obinna2_train', 'sw_yodas_teacher', 'sw_broadcast_all') else 1
        sw_lines.extend(lines * mult)

    # Balance English and Kenyan/Swahili roughly 50/50 by line count
    if en_lines and sw_lines:
        ratio = max(1, round(len(en_lines) / len(sw_lines)))
        if len(sw_lines) < len(en_lines):
            sw_lines = (sw_lines * ratio)[:len(en_lines)]
        else:
            en_lines = (en_lines * max(1, round(len(sw_lines) / len(en_lines))))[:len(sw_lines)]

    all_lines = en_lines + sw_lines
    print(f'Training BPE-{vocab_size} on {len(en_lines)} EN + {len(sw_lines)} KE/SW lines...', flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as tf:
        for line in all_lines:
            tf.write(line + '\n')
        tmp_path = tf.name

    try:
        spm.SentencePieceTrainer.train(
            input=tmp_path,
            model_prefix=out_prefix,
            vocab_size=vocab_size,
            model_type='bpe',
            character_coverage=1.0,
            unk_id=0,
            bos_id=-1,
            eos_id=-1,
            pad_id=-1,
            input_sentence_size=400000,
            shuffle_input_sentence=True,
            byte_fallback=False,
            split_digits=True,
            user_defined_symbols=[],
        )
    finally:
        os.unlink(tmp_path)

    tok = Tokenizer(out_prefix + '.model')
    samples = [
        "wewe uko wapi because the client anataka report leo",
        "hakutamani kudrive gari she knows how to drive na mkono moja",
        "walikuwanga wanafua kitambo inacover maji kubwakubwa",
        "while the liberated exiles rejoiced on the plain of meath",
        "transform your space with premium wall panel",
        "okay wacha ni cancel kwanza you do not eat ugali",
    ]
    print(f'Saved {out_prefix}.model (CTC vocab_size={tok.vocab_size})')
    for s in samples:
        pcs = tok.pieces(s)
        dec = tok.decode(tok.encode(s))
        print(f'  [{len(pcs):2d}] {pcs}')
        assert dec == normalize_text(s), f'Roundtrip mismatch: {dec!r} vs {normalize_text(s)!r}'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--vocab', type=int, default=1024)
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'bpe1024'))
    args = ap.parse_args()
    train_tokenizer(args.out, args.vocab)
