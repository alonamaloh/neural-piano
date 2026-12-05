"""Pseudo-QMF filter bank: M sub-bands at sr / M (as in Multi-band MelGAN).

The 48 kHz vocoder runs its sample-rate blocks at 16 kHz and outputs M = 3
sub-band samples per step (per channel); `synthesis` turns them into 48 kHz
audio. `analysis` (training only) splits real audio into the same bands.

Design: cosine-modulated filters from one Kaiser-windowed low-pass prototype
h (TAPS + 1 coefficients):

    analysis  h_k[n] = 2 h[n] cos((2k+1) pi/(2M) (n - TAPS/2) + (-1)^k pi/4)
    synthesis g_k[n] = 2 h[n] cos((2k+1) pi/(2M) (n - TAPS/2) - (-1)^k pi/4)

The cutoff is chosen so that |H(w)|^2 + |H(pi/M - w)|^2 is as flat as possible
(near-perfect reconstruction). Analysis + synthesis delay the signal by TAPS
samples; at inference only synthesis runs, so the added latency is TAPS/2
samples (0.65 ms at 48 kHz with TAPS = 62). Synthesis here is causal, i.e.
its output is delayed by TAPS/2 relative to a centered filter.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.signal import firwin, freqz

M_BANDS = 3
TAPS = 62
BETA = 9.0


def prototype(m=M_BANDS, taps=TAPS, beta=BETA):
    """Low-pass prototype, cutoff tuned for flat power complementarity."""
    def flatness(cutoff):
        h = firwin(taps + 1, cutoff, window=("kaiser", beta), pass_zero=True, fs=2.0)
        w, H = freqz(h, worN=2048)
        p = np.abs(H) ** 2
        band = w <= math.pi / m
        mirror = np.interp(math.pi / m - w[band], w, p)
        return np.max(np.abs(p[band] + mirror - 1.0))
    # the error has several local minima: grid first, then refine around the best
    grid = np.linspace(0.5 / m, 1.5 / m, 201)
    c0 = grid[int(np.argmin([flatness(c) for c in grid]))]
    step = grid[1] - grid[0]
    res = minimize_scalar(flatness, bounds=(c0 - step, c0 + step), method="bounded",
                          options=dict(xatol=1e-8))
    return firwin(taps + 1, res.x, window=("kaiser", beta), pass_zero=True, fs=2.0), res.fun


def filters(m=M_BANDS, taps=TAPS, beta=BETA):
    h, _ = prototype(m, taps, beta)
    n = np.arange(taps + 1)
    k = np.arange(m)[:, None]
    phase = (2 * k + 1) * math.pi / (2 * m) * (n - taps / 2)
    sign = (-1.0) ** k * math.pi / 4
    return 2 * h * np.cos(phase + sign), 2 * h * np.cos(phase - sign)     # [m, taps+1] each


class PQMF(torch.nn.Module):
    def __init__(self, m=M_BANDS, taps=TAPS, beta=BETA):
        super().__init__()
        self.m, self.taps = m, taps
        ana, syn = filters(m, taps, beta)
        self.register_buffer("ana", torch.tensor(ana, dtype=torch.float32)[:, None])   # [m, 1, L]
        # synthesis as a conv over the zero-stuffed signal, gain m for the upsampling
        self.register_buffer("syn", torch.tensor(syn * m, dtype=torch.float32)[None])  # [1, m, L]

    def analysis(self, x):
        """x [B, T] (T a multiple of m) -> sub-bands [B, m, T // m]. Centered (non-causal)."""
        y = F.conv1d(F.pad(x[:, None], (self.taps // 2, self.taps // 2)), self.ana)
        return y[:, :, ::self.m]

    def synthesis(self, s, causal=True):
        """sub-bands [B, m, n] -> audio [B, n * m]. causal: delayed by taps/2
        (what a streaming engine produces); else centered (undoes analysis)."""
        B, m, n = s.shape
        up = torch.zeros(B, m, n * m, dtype=s.dtype, device=s.device)
        up[:, :, ::m] = s
        if causal:
            return F.conv1d(F.pad(up, (self.taps, 0)), self.syn)[:, 0]
        return F.conv1d(F.pad(up, (self.taps // 2, self.taps // 2)), self.syn)[:, 0]
