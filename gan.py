"""Direct (non-sampling) vocoder: filter-bank frames + noise -> audio, trained
with spectral losses and a discriminator ("judge"), as in HiFi-GAN / UnivNet.

Generator (Vocoder), all causal:
  frames [B, F, 196]  --Linear-->  frame-rate ComplexGatedBlocks (200 Hz, wide)
                      --Linear + position-in-frame embedding, held over the
                        HOP samples of the frame, + Linear(noise)-->
                      sample-rate ComplexGatedBlocks (16 kHz, narrow, with
                        resonators tuned to the keys) --Linear--> one sample
Frame k describes samples [k*HOP, (k+1)*HOP), so the vocoder is one frame
(5 ms) behind its input.

Discriminators: multi-period (waveform, HiFi-GAN) and multi-resolution
(log-magnitude spectrograms, UnivNet). LSGAN losses + feature matching.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from logbank import HOP, N_BINS
from model import ComplexGatedBlock

WN = nn.utils.parametrizations.weight_norm


class Vocoder(nn.Module):
    def __init__(self, n_cond=N_BINS, Cf=256, Nf=256, Hf=768, nf=4,
                 Cs=128, Ns=128, Hs=256, ns=4, n_noise=8, hop=HOP, sr=16000,
                 resonators_per_key=1, checkpoint=True):
        super().__init__()
        self.hop, self.n_noise, self.checkpoint = hop, n_noise, checkpoint
        self.Nf, self.Ns, self.nf = Nf, Ns, nf
        frame_sr = sr / hop
        self.frame_stem = nn.Linear(n_cond, Cf)
        self.frame_blocks = nn.ModuleList(
            ComplexGatedBlock(Cf, Nf, Hf, frame_sr, resonators_per_key=0, fader_tau=(0.01, 10.0))
            for _ in range(nf))
        self.frame_norm = nn.RMSNorm(Cf)
        self.up = nn.Linear(Cf, Cs)
        # blend weight of the current frame at each sample of a frame (the rest
        # comes from the previous frame): a smooth ramp, no jumps every 5 ms
        self.register_buffer("ramp", ((torch.arange(hop) + 1) / hop)[:, None], persistent=False)
        self.noise_in = nn.Linear(n_noise, Cs)
        self.sample_blocks = nn.ModuleList(
            ComplexGatedBlock(Cs, Ns, Hs, sr, resonators_per_key) for _ in range(ns))
        self.out_norm = nn.RMSNorm(Cs)
        self.out = nn.Linear(Cs, 1)
        with torch.no_grad():
            self.out.weight *= 0.1

    def initial_state(self, B, dev):
        z = lambda n: torch.zeros(B, n, dtype=torch.complex64, device=dev)
        # last entry: the previous frame's upsampled vector (real), for the blend
        return ([z(self.Nf) for _ in self.frame_blocks] + [z(self.Ns) for _ in self.sample_blocks]
                + [torch.zeros(B, self.up.out_features, device=dev)])

    def _run(self, blk, x, h0):
        if self.checkpoint and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(blk, x, h0, use_reentrant=False)
        return blk(x, h0)

    def forward(self, frames, noise=None, states=None):
        """frames [B, F, n_cond] -> audio [B, F*hop] (float32), new states."""
        B, nF, _ = frames.shape
        if states is None:
            states = self.initial_state(B, frames.device)
        if noise is None:
            noise = torch.randn(B, nF * self.hop, self.n_noise, device=frames.device)
        new = []
        x = self.frame_stem(frames)
        for blk, h0 in zip(self.frame_blocks, states[:self.nf]):
            x, h = self._run(blk, x, h0)
            new.append(h)
        cur = self.up(self.frame_norm(x))                                   # [B, F, Cs]
        prev = torch.cat([states[-1][:, None].to(cur.dtype), cur[:, :-1]], 1)
        x = prev[:, :, None] + self.ramp.to(cur.dtype) * (cur - prev)[:, :, None]   # [B, F, hop, Cs]
        x = x.reshape(B, nF * self.hop, -1) + self.noise_in(noise.to(x.dtype))
        for blk, h0 in zip(self.sample_blocks, states[self.nf:-1]):
            x, h = self._run(blk, x, h0)
            new.append(h)
        new.append(cur[:, -1].float())
        return self.out(self.out_norm(x))[..., 0].float(), new


# ----------------------------------------------------------------------------
# Discriminators
# ----------------------------------------------------------------------------

class PeriodD(nn.Module):
    def __init__(self, period, ch=(32, 128, 256, 512)):
        super().__init__()
        self.p = period
        convs, c = [], 1
        for o in ch:
            convs.append(WN(nn.Conv2d(c, o, (5, 1), (3, 1), padding=(2, 0))))
            c = o
        convs.append(WN(nn.Conv2d(c, c, (5, 1), 1, padding=(2, 0))))
        self.convs = nn.ModuleList(convs)
        self.post = WN(nn.Conv2d(c, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x):
        B, T = x.shape
        x = F.pad(x, (0, (-T) % self.p), mode="reflect").view(B, 1, -1, self.p)
        fmap = []
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.1)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return x.flatten(1), fmap


class ResD(nn.Module):
    def __init__(self, n_fft, hop, ch=32):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("win", torch.hann_window(n_fft), persistent=False)
        self.convs = nn.ModuleList([
            WN(nn.Conv2d(1, ch, (3, 9), padding=(1, 4))),
            WN(nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4))),
            WN(nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4))),
            WN(nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4))),
            WN(nn.Conv2d(ch, ch, (3, 3), padding=(1, 1))),
        ])
        self.post = WN(nn.Conv2d(ch, 1, (3, 3), padding=(1, 1)))

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            S = torch.stft(x.float(), self.n_fft, self.hop, window=self.win, return_complex=True).abs()
            S = torch.log(S / (self.win.sum() / 2) + 1e-4)              # log amplitude, floor -80 dB
        x = (S.transpose(1, 2)[:, None] + 6) / 3                        # [B, 1, frames, freq]
        fmap = []
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.1)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return x.flatten(1), fmap


class Discriminators(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11), resolutions=((512, 128), (1024, 256), (2048, 512), (4096, 512))):
        super().__init__()
        self.ds = nn.ModuleList([PeriodD(p) for p in periods] + [ResD(n, h) for n, h in resolutions])

    def forward(self, x):
        return [d(x) for d in self.ds]


def d_loss(real_out, fake_out):
    return sum(((1 - r.float()) ** 2).mean() + (f.float() ** 2).mean()
               for (r, _), (f, _) in zip(real_out, fake_out))


def g_adv_loss(fake_out):
    return sum(((1 - f.float()) ** 2).mean() for f, _ in fake_out)


def fm_loss(real_out, fake_out):
    return sum((a.float().detach() - b.float()).abs().mean()
               for (_, fr), (_, ff) in zip(real_out, fake_out) for a, b in zip(fr, ff))


# ----------------------------------------------------------------------------
# Spectral loss: log-amplitude L1 + spectral convergence over several sizes
# (phase ignored). Large windows resolve the low notes.
# ----------------------------------------------------------------------------

STFT_SIZES = (256, 512, 1024, 2048, 4096, 8192)


def stft_loss(y, x, sizes=STFT_SIZES):
    """y: generated, x: real, [B, T] float32. Returns (log L1, spectral conv.)."""
    l1, sc = 0.0, 0.0
    with torch.autocast("cuda", enabled=False):
        for n in sizes:
            w = torch.hann_window(n, device=x.device)
            Y = torch.stft(y, n, n // 4, window=w, return_complex=True).abs() / (w.sum() / 2)
            X = torch.stft(x, n, n // 4, window=w, return_complex=True).abs() / (w.sum() / 2)
            l1 = l1 + (torch.log(Y + 1e-4) - torch.log(X + 1e-4)).abs().mean()
            # over the whole batch: per-clip ratios explode on near-silent clips
            sc = sc + (Y - X).norm() / X.norm().clamp(min=1e-3)
    return l1 / len(sizes), sc / len(sizes)


# ----------------------------------------------------------------------------
# Band-envelope loss: power summed over 1/3-octave bands, per short frame,
# then log, L1. Summing many bins before the log makes it follow the energy
# (bursts at attacks), not the typical level, so it catches a top end that is
# too even.
# ----------------------------------------------------------------------------

def _band_matrix(n_fft, sr, lo=250.0, hi=8000.0, per_octave=3, device="cpu"):
    f = torch.fft.rfftfreq(n_fft, 1 / sr)
    edges = lo * 2 ** (torch.arange(0, 100) / per_octave)
    edges = edges[edges <= hi * 1.001]
    m = torch.stack([((f >= a) & (f < b)).float() for a, b in zip(edges[:-1], edges[1:])])
    assert (m.sum(1) > 0).all(), "a band has no FFT bins: use a larger n_fft"
    return m.to(device)                                   # [bands, bins]


def _band_l1(y, x, n_fft, hop, sr, lo, hi, per_octave):
    w = torch.hann_window(n_fft, device=x.device)
    M = _band_matrix(n_fft, sr, lo, hi, per_octave, device=x.device)
    P = lambda s: torch.einsum("kf,bft->bkt", M,
                               torch.stft(s, n_fft, hop, window=w, return_complex=True).abs() ** 2
                               / (w.sum() / 2) ** 2)
    return (torch.log(P(y) + 1e-9) - torch.log(P(x) + 1e-9)).abs().mean()


def band_loss(y, x, sr=16000):
    """Third-octave bands from 250 Hz to 8 kHz in 8 ms frames (bursts in the highs)."""
    with torch.autocast("cuda", enabled=False):
        return _band_l1(y, x, 512, 128, sr, 250.0, 8000.0, 3)


def low_band_loss(y, x, sr=16000):
    """Half-octave bands from 31 to 250 Hz in 64 ms frames: where most of the
    piano's energy is (keeps the overall loudness right)."""
    with torch.autocast("cuda", enabled=False):
        return _band_l1(y, x, 4096, 1024, sr, 31.25, 250.0, 2)
