"""Perceived loudness (ITU-R BS.1770 K-weighting, without gating) and matching a rendering to a reference.

    from loudness import lufs, match
    y_matched, gain_db = match(y, reference, sr)      # y scaled so its loudness equals the reference's
"""
import numpy as np
from scipy.signal import bilinear, lfilter


def _k_filters(sr):
    # BS.1770 pre-filter (high shelf, +4 dB above ~1.5 kHz) and RLB high-pass (~38 Hz), designed for sr
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = np.tan(np.pi * f0 / sr); Vh = 10 ** (G / 20); Vb = Vh ** 0.4996667741545416
    a0 = 1 + K / Q + K * K
    b1 = [(Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0]
    a1 = [1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0]
    f0, Q = 38.13547087602444, 0.5003270373238773
    K = np.tan(np.pi * f0 / sr)
    a2 = [1, 2 * (K * K - 1) / (1 + K / Q + K * K), (1 - K / Q + K * K) / (1 + K / Q + K * K)]
    b2 = [1, -2, 1]
    return (b1, a1), (b2, a2)


def lufs(x, sr):
    x = np.asarray(x, dtype=np.float64)
    x = x[:, None] if x.ndim == 1 else x
    (b1, a1), (b2, a2) = _k_filters(sr)
    z = np.stack([lfilter(b2, a2, lfilter(b1, a1, x[:, c])) for c in range(x.shape[1])], 1)
    return -0.691 + 10 * np.log10(np.sum(np.mean(z ** 2, 0)) + 1e-30)


def match(y, ref, sr):
    g = lufs(ref, sr) - lufs(y, sr)
    return y * 10 ** (g / 20), g
