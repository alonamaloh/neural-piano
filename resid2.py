"""Two-branch residual for the oscillator piano: mechanical noise vs. room/ambient noise.

The residual (everything that is not a steady partial) is split by construction:

  Mechanical branch (MechBranch): a small gan48.Vocoder48 (64 sample-rate channels, no key
    resonators) fed ONLY the onset-locked parts of KeyNetOsc's residual: the struck keys' noise
    spectra and the knock/pedal spectra (no steady floor). Its sub-band output is multiplied by a
    learned gate driven by that input's energy, so it is silent when nothing mechanical happens.

  Ambient branch (AmbientBranch): no sample-rate network. A small frame-rate (500 Hz) network sets
    the gains of NB bands of filtered Gaussian noise per channel, from (a) the steady noise floor
    (incl. the year's EQ) and (b) the loudness of everything (KeyNetOsc's predicted frames) per
    octave, smoothed causally over ~200 ms. Without fast timing it cannot make attacks: it makes
    hiss, air and diffuse room sound that swells with the music.

The plugin's "Room & noise" control scales the ambient branch only.

Band noise: independent white Gaussian noise per band and channel through fixed Butterworth band-pass
filters (band_filters()); the C++ engine runs the same filters on its own noise, so the statistics match
training. (Until 2026-12-06 one noise was shared by all bands: neighbouring bands interfered at their edges,
up to 18 dB dips, heard as stripes above 5 kHz.)
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, sosfilt

from gan48 import HOP, M, SR, SUB_HOP, Vocoder48

N_BANDS = 24
F_LO, F_HI = 40.0, 22000.0
SMOOTH_S = 0.2                 # loudness smoothing time constant (s)


def band_edges(n=N_BANDS, lo=F_LO, hi=F_HI):
    return np.geomspace(lo, hi, n + 1)


def band_filters(sr=SR, n=N_BANDS):
    """Second-order-section band-pass filters (order 2 Butterworth per band -> 2 sections)."""
    e = band_edges(n)
    return [butter(2, [e[i], min(e[i + 1], sr / 2 * 0.999)], btype="bandpass", fs=sr, output="sos") for i in range(n)]


def make_noise_bank(seconds=60.0, seed=0, path=None):
    """[2, N_BANDS, seconds * SR] float16 band noise, unit-variance white input (cached on disk)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    out = np.zeros((2, N_BANDS, n), np.float16)
    sos = band_filters()
    for c in range(2):
        for b in range(N_BANDS):          # independent noise per band: powers add (shared noise interferes at band edges)
            w = rng.standard_normal(n).astype(np.float64)
            out[c, b] = sosfilt(sos[b], w).astype(np.float16)
    if path:
        np.save(path, out)
    return out


class MechBranch(nn.Module):
    def __init__(self, n_bins=228, Cf=96, nf=3, Cs=64, ns=4, n_noise=8):
        super().__init__()
        self.voc = Vocoder48(n_bins=n_bins, n_ch=2, Cf=Cf, Nf=Cf, Hf=3 * Cf, nf=nf, Cs=Cs, Ns=Cs, Hs=2 * Cs, ns=ns,
                             n_noise=n_noise, resonators_per_key=0)
        self.n_noise = n_noise
        with torch.no_grad():
            self.voc.out.weight.mul_(0.1)                 # start quiet (the teacher's residual is ~15 dB below a fresh net)
        self.gate_a = nn.Parameter(torch.tensor(1.0))      # gate = sigmoid(a * (log-energy - b))
        self.gate_b = nn.Parameter(torch.tensor(-2.0))

    def initial_state(self, B, dev):
        return self.voc.initial_state(B, dev) + [torch.zeros(B, device=dev)]

    def forward(self, mech, noise, states=None):
        """mech: normalized log frames [B, F, 2, nb] (noise + knocks, with the year EQ).
        -> sub-bands [B, 2, M, F * 32], states."""
        B, nF = mech.shape[:2]
        if states is None:
            states = self.initial_state(B, mech.device)
        sub, st = self.voc(mech, noise, states[:-1])
        e = torch.logsumexp(3.0 * mech.float().flatten(2), -1) / 3.0               # log energy per frame (normalized units)
        g = torch.sigmoid(self.gate_a * (e - self.gate_b))                         # [B, F]
        prev = torch.cat([states[-1][:, None], g[:, :-1]], 1)
        ramp = (torch.arange(SUB_HOP, device=mech.device) + 1) / SUB_HOP
        gs = (prev[:, :, None] + ramp * (g - prev)[:, :, None]).reshape(B, -1)        # [B, F * 32]
        return sub * gs[:, None, None], st + [g[:, -1]]


class AmbientBranch(nn.Module):
    def __init__(self, n_bins=228, C=64, n_oct=9):
        super().__init__()
        self.n_oct = n_oct
        self.inp = nn.Linear(2 * n_bins + 2 * (n_oct + 1), C)
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(C, C), nn.SiLU(), nn.Linear(C, 2 * N_BANDS))
        with torch.no_grad():
            self.mlp[-1].weight.mul_(0.1)
            self.mlp[-1].bias.fill_(-6.0)                                       # starts quiet
        self.a = math.exp(-HOP / SR / SMOOTH_S)

    def loudness(self, pred):
        """KeyNetOsc frames [B, F, 2, nb] -> octave energies (+ total), log, per channel: [B, F, 2, n_oct + 1]."""
        p = 3.0 * pred.float()
        nb = p.shape[-1]
        n = self.n_oct * 24
        bands = torch.logsumexp(p[..., :n].unflatten(-1, (self.n_oct, 24)), -1)
        tot = torch.logsumexp(p, -1, keepdim=True)
        return torch.cat([bands, tot], -1) / 3.0

    def smooth(self, x, state):
        """Causal exponential smoothing over frames of power (in log domain): [B, F, ...]."""
        a = self.a
        pw = torch.exp(3.0 * x)
        T = pw.shape[1]
        k = (1 - a) * a ** torch.arange(T, device=x.device, dtype=torch.float32).flip(0)   # kernel, oldest first
        flat = pw.flatten(2).transpose(1, 2).reshape(-1, 1, T)
        y = F.conv1d(F.pad(flat, (T - 1, 0)), k.view(1, 1, -1))                          # causal convolution
        y = y.view(pw.shape[0], -1, T).transpose(1, 2).reshape(pw.shape)
        if state is not None:                                                            # carry-in from the past
            y = y + state[:, None] * (a ** (torch.arange(T, device=x.device) + 1)).view(1, T, *([1] * (pw.dim() - 2)))
        return torch.log(y + 1e-30) / 3.0, y[:, -1]

    def gains(self, floor_frames, pred, state=None):
        """-> log amplitude per band and channel [B, F, 2, N_BANDS], new smoothing state."""
        L, st = self.smooth(self.loudness(pred), state)
        x = torch.cat([floor_frames.float().flatten(2), L.flatten(2)], -1)
        o = self.mlp(self.inp(x)).view(*x.shape[:2], 2, N_BANDS)
        return o, st

    def forward(self, floor_frames, pred, band_noise, state=None):
        """band_noise [B, 2, N_BANDS, F * HOP] (48 kHz) -> audio [B, 2, F * HOP], new state."""
        o, st = self.gains(floor_frames, pred, None if state is None else state[0])
        A = torch.exp(o)                                                                   # amplitude per frame
        B, nF = A.shape[:2]
        prev = torch.cat([state[1][:, None] if state is not None else A[:, :1], A[:, :-1]], 1)
        ramp = (torch.arange(HOP, device=A.device) + 1) / HOP
        Ai = prev[:, :, None] + ramp[None, None, :, None, None] * (A - prev)[:, :, None]   # [B, F, HOP, 2, NB]
        Ai = Ai.reshape(B, nF * HOP, 2, N_BANDS).permute(0, 2, 3, 1)                       # [B, 2, NB, T]
        return (Ai * band_noise).sum(2), (st, A[:, -1])
