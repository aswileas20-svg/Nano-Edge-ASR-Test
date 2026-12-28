"""Production inference CLI & Python API for nano-edge-asr v2 with word- & segment-level timestamps.

Supports PyTorch (.pt) or INT8/FP32 ONNX (.onnx), optional KenLM beam search (bilingual3.arpa),
and outputs plain text, JSON (with word timestamps), SRT, or WebVTT.

Usage:
    python -m asr.v2.transcribe audio.wav [--ckpt out/V2_R2/best.pt] [--lm data/bilingual3.arpa] [--format json|srt|vtt|txt]
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import torch

from ..segment import segments
from .model import FastConformerCTC
from .tokenizer import DEFAULT_MODEL, Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FRAME_SEC = 0.04  # 4x subsampling on 100 fps log-mel = 25 fps (40 ms/frame)


def load_audio_16k(path: str, enhance: bool = True) -> np.ndarray:
    cmd = ['ffmpeg', '-v', 'error', '-i', path]
    if enhance:
        cmd += ['-af', 'highpass=f=80,dynaudnorm=f=150:g=15']
    cmd += ['-ac', '1', '-ar', '16000', '-f', 'f32le', 'pipe:1']
    p = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


def _greedy_word_timestamps(lp_np: np.ndarray, tok: Tokenizer, offset_s: float) -> list[dict]:
    """Extract word-level timestamps directly from CTC greedy argmax frames."""
    ids = lp_np.argmax(-1).tolist()
    spans = []  # (token_id, start_frame, end_frame)
    prev = 0
    for t, idx in enumerate(ids):
        if idx != 0:
            if idx != prev:
                spans.append([idx, t, t + 1])
            else:
                spans[-1][2] = t + 1
        prev = idx

    words = []
    cur_ids, cur_s, cur_e = [], None, None
    for idx, s, e in spans:
        piece = tok.sp.id_to_piece(idx - 1)
        if piece.startswith('▁') and cur_ids:
            w = tok.decode(cur_ids)
            if w:
                words.append({'word': w, 'start': round(offset_s + cur_s * FRAME_SEC, 2), 'end': round(offset_s + cur_e * FRAME_SEC, 2)})
            cur_ids, cur_s, cur_e = [idx], s, e
        else:
            if cur_s is None:
                cur_s = s
            cur_ids.append(idx)
            cur_e = e
    if cur_ids:
        w = tok.decode(cur_ids)
        if w:
            words.append({'word': w, 'start': round(offset_s + cur_s * FRAME_SEC, 2), 'end': round(offset_s + cur_e * FRAME_SEC, 2)})
    return words


def _beam_word_timestamps(
    lp_np: np.ndarray,
    decoder,
    offset_s: float,
    beam_width: int = 32,
    aed_model=None,
    tok: Tokenizer | None = None,
    enc_x=None,
    enc_mask=None,
    aed_rescore: float = 0.8,
    nbest: int = 32,
    has_lm: bool = True,
) -> list[dict]:
    """Extract 40ms word-level timestamps from pyctcdecode beam search (+ optional parallel AED N-best rescoring)."""
    beams = decoder.decode_beams(lp_np, beam_width=beam_width)
    if not beams:
        return []
    # beams[i] = (text, lm_state, text_frames, logit_score, lm_score)
    chosen = beams[0]
    if aed_model is not None and aed_rescore > 0.0 and enc_x is not None and tok is not None:
        seen, uniq, b_scores = set(), [], []
        for bm in beams[:nbest]:
            if bm[0] not in seen:
                seen.add(bm[0])
                uniq.append(bm)
                b_scores.append(bm[4] if has_lm else bm[3])
        if len(uniq) > 1:
            cand_ids = [tok.encode(bm[0]) for bm in uniq]
            aed_scores = aed_model.score_candidates(enc_x, enc_mask, cand_ids)
            best_k = max(range(len(uniq)), key=lambda k: b_scores[k] + aed_rescore * aed_scores[k])
            chosen = uniq[best_k]
    text_frames = chosen[2]
    words = []
    for word, (sf, ef) in text_frames:
        w = word.strip()
        if w:
            words.append({
                'word': w,
                'start': round(offset_s + sf * FRAME_SEC, 2),
                'end': round(offset_s + max(ef, sf + 1) * FRAME_SEC, 2),
            })
    return words


def _fmt_ts(sec: float, sep: str = ',') -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    return f'{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}'


class Transcriber:
    def __init__(
        self,
        ckpt: str,
        lm: str = '',
        punct_ckpt: str = '',
        threads: int = 1,
        beam_width: int = 48,
        aed_rescore: float = 0.8,
        nbest: int = 32,
        n_loops: int = 0,
    ):
        torch.set_num_threads(threads)
        self.beam_width = beam_width
        self.aed_rescore = aed_rescore
        self.nbest = nbest
        self.n_loops = n_loops
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        self.model = FastConformerCTC(**ck['cfg']).eval()
        self.model.load_state_dict(ck['model'])
        self.tok = Tokenizer(ck.get('tok', DEFAULT_MODEL))
        self.use_aed = (self.model.aed is not None) and (aed_rescore > 0.0)
        self.has_lm = bool(lm and os.path.exists(lm))
        self.decoder = None
        if self.has_lm or self.use_aed:
            from pyctcdecode import build_ctcdecoder
            if self.has_lm:
                wp = lm.replace('.arpa', '_words.txt')
                uni = open(wp).read().splitlines() if os.path.exists(wp) else None
                self.decoder = build_ctcdecoder(self.tok.ctc_labels(), kenlm_model_path=lm, unigrams=uni, alpha=0.25, beta=1.5, unk_score_offset=-5.0)
            else:
                self.decoder = build_ctcdecoder(self.tok.ctc_labels())
        self.punct = None
        if punct_ckpt and os.path.exists(punct_ckpt):
            from .punct import Punctuator
            self.punct = Punctuator(punct_ckpt)

    def transcribe(self, wav: np.ndarray, max_seg: float = 18.0) -> dict:
        t0 = time.time()
        all_words = []
        seg_out = []
        with torch.no_grad():
            for s, e in segments(wav, max_s=max_seg):
                offset_s = s / 16000.0
                mel, nm = self.model.front(torch.from_numpy(wav[s:e])[None], torch.tensor([e - s]))
                ex, n4, em, _ = self.model.features(mel, nm, n_loops=self.n_loops)
                lp = self.model.head(ex).log_softmax(-1)
                arr = lp[0, :n4[0]].numpy()
                ws = (
                    _beam_word_timestamps(
                        arr, self.decoder, offset_s, self.beam_width,
                        aed_model=self.model.aed if self.use_aed else None,
                        tok=self.tok,
                        enc_x=ex[:, :n4[0]] if self.use_aed else None,
                        enc_mask=em[:, :n4[0]] if self.use_aed else None,
                        aed_rescore=self.aed_rescore,
                        nbest=self.nbest,
                        has_lm=self.has_lm,
                    )
                    if self.decoder is not None
                    else _greedy_word_timestamps(arr, self.tok, offset_s)
                )
                if ws:
                    seg_txt = self.punct.punctuate_words(ws) if self.punct is not None else ' '.join(x['word'] for x in ws)
                    seg_out.append({
                        'start': ws[0]['start'],
                        'end': ws[-1]['end'],
                        'text': seg_txt,
                        'words': ws,
                    })
                    all_words.extend(ws)
        elapsed = time.time() - t0
        dur = len(wav) / 16000.0
        full_text = self.punct.punctuate_words(all_words) if (self.punct is not None and all_words) else ' '.join(x['word'] for x in all_words)
        return {
            'text': full_text,
            'duration': round(dur, 2),
            'elapsed': round(elapsed, 3),
            'rtf': round(elapsed / max(dur, 1e-6), 4),
            'segments': seg_out,
            'words': all_words,
        }


def to_srt(result: dict) -> str:
    lines = []
    for idx, seg in enumerate(result['segments'], 1):
        lines.append(f"{idx}\n{_fmt_ts(seg['start'], ',')} --> {_fmt_ts(seg['end'], ',')}\n{seg['text']}\n")
    return '\n'.join(lines)


def to_vtt(result: dict) -> str:
    lines = ['WEBVTT\n']
    for seg in result['segments']:
        lines.append(f"{_fmt_ts(seg['start'], '.')} --> {_fmt_ts(seg['end'], '.')}\n{seg['text']}\n")
    return '\n'.join(lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('audio')
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'out', 'V2_R2', 'best.pt'))
    ap.add_argument('--lm', default=os.path.join(ROOT, 'data', 'bilingual3.arpa'))
    ap.add_argument('--no-lm', action='store_true')
    ap.add_argument('--punct', default=os.path.join(ROOT, 'out', 'punct_v2.pt'))
    ap.add_argument('--no-punct', action='store_true')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--format', choices=['txt', 'json', 'srt', 'vtt'], default='srt')
    a = ap.parse_args()

    tr = Transcriber(a.ckpt, lm=('' if a.no_lm else a.lm), punct_ckpt=('' if a.no_punct else a.punct), threads=a.threads)
    res = tr.transcribe(load_audio_16k(a.audio))
    if a.format == 'json':
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif a.format == 'srt':
        print(to_srt(res))
    elif a.format == 'vtt':
        print(to_vtt(res))
    else:
        print(res['text'])
