"""Long audio -> segments of at most `max_s` seconds, cut at the quietest 100 ms window in the last third of each stretch."""
import numpy as np


def segments(w, sr=16000, max_s=15.0, min_s=5.0):
    """w: float waveform -> list of (start, end) sample indices."""
    hop = sr // 100
    e = np.sqrt(np.convolve(w.astype(np.float64) ** 2, np.ones(hop * 10) / (hop * 10), 'same'))[::hop]  # 100 ms RMS per 10 ms
    out, s = [], 0
    while len(w) - s > max_s * sr:
        a, b = s + int(min_s * sr), s + int(max_s * sr)
        cut = (a // hop + int(np.argmin(e[a // hop:b // hop]))) * hop
        out.append((s, cut)); s = cut
    out.append((s, len(w)))
    return out
