"""Log-frequency spectrogram from a causal, constant-Q filter bank.

Bins are 2 per semitone, starting at A0 (27.5 Hz): 196 bins up to ~7.7 kHz.
Each bin is a chain of ORDER complex one-pole resonators,

    y[t] = r e^{iw} y[t-1] + (1 - r) x[t]      (per stage)

so its peak gain is 1 and it uses only past audio. The decay 1 - r is a fixed
fraction of w: every bin rings for the same number of periods (constant Q),
long for low notes, short for high ones. The width is set so that neighboring
bins cross at -3 dB.

Output: log power, averaged over frames of HOP samples (5 ms), one frame per
hop. Frame k describes audio samples [k*HOP, (k+1)*HOP).

The module constants describe the original 16 kHz bank. LogBank(**BANK48) is
the 48 kHz one: same grid from A0, 228 bins (up to ~19.3 kHz), 2 ms frames.
Stereo: fold the channels into the batch ([B, 2, T] -> [2B, T]).
"""

import math

import torch

from scan_triton import scan_forward

BINS_PER_SEMITONE = 2
N_BINS = 196
F_MIN = 27.5
ORDER = 4
HOP = 80
LOG_FLOOR = 1e-9    # power floor (about -90 dB re full-scale sine)

BANK48 = dict(sr=48000, n_bins=228, hop=96)
PRE_ROLL_SECONDS = 1.0


def _scan(a, b, h0):
    """h[t] = a[t] h[t-1] + b[t]: Triton on CUDA, chunked PyTorch on the CPU (tests)."""
    if b.is_cuda:
        return scan_forward(a, b, h0)
    from model import linear_scan_torch
    return linear_scan_torch(torch.log(a), b, h0)


def bin_frequencies(n_bins=N_BINS):
    k = torch.arange(n_bins, dtype=torch.float64)
    return F_MIN * 2 ** (k / (12 * BINS_PER_SEMITONE))


def poles(sr, n_bins=N_BINS):
    """Complex pole of every bin (all ORDER stages share it), float64."""
    f = bin_frequencies(n_bins)
    assert f[-1] < sr / 2, "top bin above Nyquist"
    w = 2 * math.pi * f / sr
    half_spacing = w * (2 ** (1 / (24 * BINS_PER_SEMITONE)) - 1)  # to the -3 dB point
    alpha = half_spacing / math.sqrt(2 ** (1 / ORDER) - 1)        # per-stage 1 - r
    r = torch.exp(-alpha)
    return r * torch.exp(1j * w)


class LogBank(torch.nn.Module):
    def __init__(self, sr=16000, n_bins=N_BINS, hop=HOP):
        super().__init__()
        self.sr, self.n_bins, self.hop = sr, n_bins, hop
        self.pre_roll = int(PRE_ROLL_SECONDS * sr) // hop * hop
        p = poles(sr, n_bins)
        self.register_buffer("a", p.to(torch.complex64))
        self.register_buffer("gain", (1 - p.abs()).to(torch.float32))

    def settle_seconds(self):
        """Roughly how long the lowest bin needs to forget its start state."""
        return 3 * ORDER / (1 - self.a.abs().max().item()) / self.sr

    @torch.no_grad()
    def frames(self, audio, chunk=4):
        """audio [B, T] (T a multiple of hop) -> log power frames [B, T // hop, n_bins]."""
        N, H = self.n_bins, self.hop
        out = []
        with torch.autocast("cuda", enabled=False):
            for x in audio.float().split(chunk):
                B, T = x.shape
                a = self.a.expand(B, T, N).contiguous()
                h0 = torch.zeros(B, N, dtype=torch.complex64, device=x.device)
                y = (x[..., None] * self.gain).to(torch.complex64)
                for stage in range(ORDER):
                    y = _scan(a, y.contiguous(), h0)
                    if stage < ORDER - 1:
                        y = y * self.gain
                p = (y.abs() ** 2).view(B, T // H, H, N).mean(2)
                out.append(torch.log(p + LOG_FLOOR))
        return torch.cat(out)


def per_sample(frames, n):
    """Hold each frame over its HOP samples: [B, F, N] -> [B, n, N]."""
    return frames.repeat_interleave(HOP, dim=1)[:, :n]


PRE_ROLL = 16000          # samples of audio before a clip, to warm up the filters
NORM_MEAN, NORM_STD = -16.0, 3.0


def spec_features(bank, pre, audio):
    """Per-sample conditioning for `audio` [B, n]: normalized log power of the
    frame each sample falls in. `pre` [B, PRE_ROLL] is the audio just before it."""
    n = audio.shape[1]
    full = torch.cat([pre, audio], dim=1)
    pad = (-full.shape[1]) % HOP
    full = torch.nn.functional.pad(full, (0, pad))
    f = bank.frames(full)[:, pre.shape[1] // HOP:]
    return per_sample((f - NORM_MEAN) / NORM_STD, n)


# ----------------------------------------------------------------------------
# Differentiable version, for using the filter bank as a training loss
# ----------------------------------------------------------------------------

class _ConstScan(torch.autograd.Function):
    """h[t] = a[t] h[t-1] + b[t] with constant a: gradient for b only."""

    @staticmethod
    def forward(ctx, a, b, h0):
        ctx.save_for_backward(a)
        return _scan(a, b.contiguous(), h0.contiguous())

    @staticmethod
    def backward(ctx, g):
        a, = ctx.saved_tensors
        a_next = torch.cat([a[:, 1:], torch.zeros_like(a[:, :1])], dim=1).conj()
        lam = _scan(a_next.flip(1).contiguous(), g.flip(1).contiguous(),
                    torch.zeros_like(g[:, 0])).flip(1)
        return None, lam, None


def _frames_grad(bank, warm, audio):
    B, T = audio.shape
    N, H = bank.n_bins, bank.hop
    with torch.no_grad():  # filter states after the warm-up audio
        a = bank.a.expand(B, warm.shape[1], N).contiguous()
        h0 = torch.zeros(B, N, dtype=torch.complex64, device=audio.device)
        y, states = (warm[..., None] * bank.gain).to(torch.complex64), []
        for stage in range(ORDER):
            y = _scan(a, y.contiguous(), h0)
            states.append(y[:, -1].clone())
            y = y * bank.gain
    a = bank.a.expand(B, T, N).contiguous()
    y = (audio[..., None] * bank.gain).to(torch.complex64)
    for stage in range(ORDER):
        y = _ConstScan.apply(a, y, states[stage])
        if stage < ORDER - 1:
            y = y * bank.gain
    p = (y.real ** 2 + y.imag ** 2).view(B, T // H, H, N).mean(2)
    return torch.log(p + LOG_FLOOR)


def bank_loss(bank, warm_gen, gen, warm_real, real, chunk=4):
    """Mean |log power difference| (nats) between the filter-bank frames of
    generated and real audio, each bank warmed up on its own preceding audio.
    Every semitone counts the same, so low notes weigh as much as high ones."""
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        R = torch.cat([_frames_grad(bank, w, r) for w, r in
                       zip(warm_real.float().split(chunk), real.float().split(chunk))])
    total = 0.0
    with torch.autocast("cuda", enabled=False):
        for w, g, r in zip(warm_gen.float().split(chunk), gen.float().split(chunk), R.split(chunk)):
            G = torch.utils.checkpoint.checkpoint(_frames_grad, bank, w, g, use_reentrant=False)
            total = total + (G - r).abs().sum()
    return total / R.numel()
