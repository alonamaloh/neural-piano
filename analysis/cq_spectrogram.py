"""Log-frequency spectrogram (constant-Q, or fixed bandwidth with bw_hz): one row per pixel, log-spaced, each row a band-pass of constant relative width.

    from cq_spectrogram import cq
    freqs, times, power_db = cq(x, sr, f_lo=27.5, f_hi=20000, rows=700, q=34, hop_s=0.01)

Method: one FFT of the whole signal; for row k, the FFT bins within +-f_k/q of f_k, weighted by a Hann
bump (full width 2 f_k/q; -6 dB width f_k/q, a quarter tone at q = 34), are inverse-transformed to a short
complex signal (the band's envelope); its power is averaged onto the frame grid. Time resolution follows
the bandwidth: about q/f_k seconds (1.2 s at 27.5 Hz, 34 ms at 1 kHz).
"""
import numpy as np


def cq(x, sr, f_lo=27.5, f_hi=20000.0, rows=700, q=34.0, hop_s=0.01, bw_hz=None):
    """bw_hz: a fixed half-width for every row (same time resolution everywhere, like an STFT, but evaluated
    at exactly one log-spaced frequency per row); None: constant-Q (half-width f/q)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    X = np.fft.rfft(x)
    df = sr / n
    freqs = np.geomspace(f_lo, f_hi, rows)
    n_frames = int(n / sr / hop_s)
    times = (np.arange(n_frames) + 0.5) * hop_s
    out = np.zeros((rows, n_frames))
    for k, fk in enumerate(freqs):
        bw = bw_hz if bw_hz else fk / q
        i0, i1 = max(int((fk - bw) / df), 0), min(int((fk + bw) / df) + 1, len(X))
        if i1 - i0 < 2:
            continue
        w = 0.5 + 0.5 * np.cos(np.pi * (np.arange(i0, i1) * df - fk) / bw)
        band = X[i0:i1] * w
        m = 1 << int(np.ceil(np.log2(max(i1 - i0, 2) * 2)))            # oversample the envelope 2x
        env = np.fft.ifft(band, m) * (m / n)                            # complex envelope at rate m * df
        p = np.abs(env) ** 2
        te = np.arange(m) / (m * df)
        out[k] = np.interp(times, te, p, period=n / sr)
    return freqs, times, 10 * np.log10(out * 4 + 1e-20)
