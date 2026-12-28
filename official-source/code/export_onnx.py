"""Export FastConformer-BPE (nano-edge-asr v2) to ONNX FP32 + INT8 (~10 MB) and benchmark CPU RTF.

Usage:
    python -m asr.v2.export_onnx out/V2_R2/best.pt [--out-dir out/V2_R2/onnx]
"""
import argparse
import os
import time

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from .model import FastConformerCTC, collapse, params
from .tokenizer import DEFAULT_MODEL, Tokenizer


class MelEncoderExport(nn.Module):
    """ONNX-clean wrapper: normalized log-mel (B, 80, T) + lengths (B,) -> log_probs (B, T4, V), n4 (B,), enc (B, T4, D)."""

    def __init__(self, model: FastConformerCTC, n_loops: int = 0):
        super().__init__()
        self.model = model
        self.n_loops = n_loops

    def forward(self, mel, n):
        x, n4, _, _ = self.model.features(mel, n, n_loops=self.n_loops)
        lp = self.model.head(x).log_softmax(-1)
        return lp, n4, x


class AEDExport(nn.Module):
    """ONNX-clean wrapper for parallel AED N-best rescoring: (y_in, enc_x, enc_mask) -> logits."""

    def __init__(self, aed):
        super().__init__()
        self.aed = aed

    def forward(self, y_in, enc_x, enc_mask):
        return self.aed(y_in, enc_x, enc_mask)


def export(ckpt: str, out_dir: str, n_loops: int = 0):
    os.makedirs(out_dir, exist_ok=True)
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    model = FastConformerCTC(**ck['cfg']).eval()
    model.load_state_dict(ck['model'])
    tok = Tokenizer(ck.get('tok', DEFAULT_MODEL))

    wrapper = MelEncoderExport(model, n_loops=n_loops).eval()
    mel_dummy = torch.randn(1, 80, 400)  # 4 s
    n_dummy = torch.tensor([400], dtype=torch.long)

    fp32_path = os.path.join(out_dir, 'nano_edge_asr_v2_fp32.onnx')
    int8_path = os.path.join(out_dir, 'nano_edge_asr_v2_int8.onnx')

    print(f'Exporting {ckpt} ({params(model):,} params, loops={n_loops or model.loops}) -> {fp32_path} ...', flush=True)
    torch.onnx.export(
        wrapper,
        (mel_dummy, n_dummy),
        fp32_path,
        input_names=['mel', 'mel_len'],
        output_names=['log_probs', 'out_len', 'enc'],
        dynamic_axes={'mel': {0: 'B', 2: 'T'}, 'mel_len': {0: 'B'}, 'log_probs': {0: 'B', 1: 'T4'}, 'out_len': {0: 'B'}, 'enc': {0: 'B', 1: 'T4'}},
        opset_version=17,
        dynamo=False,
    )

    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)
    print(f'Encoder FP32: {os.path.getsize(fp32_path)/1e6:.2f} MB | INT8: {os.path.getsize(int8_path)/1e6:.2f} MB')

    if model.aed is not None:
        aed_fp32 = os.path.join(out_dir, 'nano_edge_asr_aed_fp32.onnx')
        aed_int8 = os.path.join(out_dir, 'nano_edge_asr_aed_int8.onnx')
        aed_wrap = AEDExport(model.aed).eval()
        y_dummy = torch.randint(1, 1025, (4, 16), dtype=torch.long)
        ex_dummy = torch.randn(4, 100, model.d)
        em_dummy = torch.ones(4, 100, dtype=torch.bool)
        torch.onnx.export(
            aed_wrap,
            (y_dummy, ex_dummy, em_dummy),
            aed_fp32,
            input_names=['y_in', 'enc_x', 'enc_mask'],
            output_names=['logits'],
            dynamic_axes={'y_in': {0: 'N', 1: 'L'}, 'enc_x': {0: 'N', 1: 'T4'}, 'enc_mask': {0: 'N', 1: 'T4'}, 'logits': {0: 'N', 1: 'L'}},
            opset_version=17,
            dynamo=False,
        )
        quantize_dynamic(aed_fp32, aed_int8, weight_type=QuantType.QInt8)
        print(f'AED FP32: {os.path.getsize(aed_fp32)/1e6:.2f} MB | INT8: {os.path.getsize(aed_int8)/1e6:.2f} MB')

    # Verify parity and 1-thread CPU RTF on a real 10s speech clip
    from .corpus import Corpus
    c = Corpus(['ls_dev_clean'], max_sec=15.0)
    wav = torch.from_numpy(c.wav(0))[None]
    wlen = torch.tensor([wav.shape[1]], dtype=torch.long)
    dur = wav.shape[1] / 16000.0

    with torch.no_grad():
        mel, n = model.front(wav, wlen)
        lp_pt, n4_pt, _ = wrapper(mel, n)
    ref_txt = tok.decode(collapse(lp_pt[0, :n4_pt[0]].argmax(-1).tolist()))
    print('PyTorch greedy:', ref_txt[:100])

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    for tag, path in [('ONNX FP32', fp32_path), ('ONNX INT8', int8_path)]:
        sess = ort.InferenceSession(path, opts, providers=['CPUExecutionProvider'])
        feed = {'mel': mel.numpy(), 'mel_len': n.numpy()}
        sess.run(None, feed)
        t0 = time.time()
        for _ in range(5):
            lp_ox, n4_ox, _ = sess.run(None, feed)
        dt = (time.time() - t0) / 5
        diff = float(np.max(np.abs(lp_pt.numpy() - lp_ox)))
        txt = tok.decode(collapse(lp_ox[0, :n4_ox[0]].argmax(-1).tolist()))
        print(f'{tag}: RTF={dt/dur:.5f} ({dur/dt:.0f}x RT, 1 CPU thread) max_diff={diff:.4f} | {txt[:100]}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('--out-dir', default='')
    ap.add_argument('--n-loops', type=int, default=0)
    a = ap.parse_args()
    out_d = a.out_dir or os.path.join(os.path.dirname(a.ckpt), 'onnx')
    export(a.ckpt, out_d, n_loops=a.n_loops)
