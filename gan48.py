"""48 kHz stereo vocoder: stereo filter-bank frames (2 ms) + noise -> 48 kHz stereo audio.

Same idea as gan.Vocoder, with three changes:
  - input: LogBank(**BANK48) frames of both channels, [B, F, 2, 228], 500 Hz;
    frame-rate blocks are narrower (C = 128) since there are 2.5x more frames.
  - the sample-rate blocks still run at 16 kHz (32 steps per 2 ms frame), but
    output 6 numbers per step: 3 PQMF sub-bands x 2 channels. pqmf.PQMF
    turns them into 48 kHz audio per channel.
  - warm start from a 16 kHz gan.Vocoder (from_vocoder16): sample blocks,
    noise input and output layer are copied, the output into band 0 (0-8 kHz)
    of both channels. Band 0 at gain 1 rebuilds the 16 kHz signal at 48 kHz
    exactly (measured: 0.00 dB up to 5 kHz), so the start sounds like the
    16 kHz vocoder, in mono; the frame-rate part is new.

All causal. Frame k describes 48 kHz samples [k*96, (k+1)*96) = sub-band
steps [k*32, (k+1)*32). The causal PQMF synthesis adds 31 samples (0.65 ms)
at inference; in training the centered synthesis is used (same signal, no
shift), so the output lines up with the real audio.

Losses (stereo_losses): spectral, filter-bank and band losses on L, R, and
for the stereo image on M = (L+R)/2 and S = (L-R)/2; window sizes 3x those
of the 16 kHz vocoder (same durations). The judges see L and R as separate
clips.
"""

import torch
import torch.nn as nn
import torch.utils.checkpoint

from gan import Discriminators, _band_l1, stft_loss
from logbank import BANK48, NORM_MEAN, NORM_STD, LogBank, bank_loss
from model import ComplexGatedBlock
from pqmf import PQMF

SR = 48000
SUB_SR = 16000
M = 3                       # PQMF bands
HOP = BANK48["hop"]         # 96 samples at 48 kHz = 2 ms
SUB_HOP = HOP // M          # 32 sub-band steps per frame
N_BINS = BANK48["n_bins"]   # 228
N_CH = 2


class Vocoder48(nn.Module):
    def __init__(self, n_bins=N_BINS, n_ch=N_CH, Cf=128, Nf=128, Hf=384, nf=4,
                 Cs=128, Ns=128, Hs=256, ns=4, n_noise=8, resonators_per_key=1, checkpoint=True):
        super().__init__()
        self.n_ch, self.n_noise, self.checkpoint = n_ch, n_noise, checkpoint
        self.Nf, self.Ns, self.nf = Nf, Ns, nf
        self.frame_stem = nn.Linear(n_ch * n_bins, Cf)
        self.frame_blocks = nn.ModuleList(
            ComplexGatedBlock(Cf, Nf, Hf, SR / HOP, resonators_per_key=0, fader_tau=(0.01, 10.0))
            for _ in range(nf))
        self.frame_norm = nn.RMSNorm(Cf)
        self.up = nn.Linear(Cf, Cs)
        self.register_buffer("ramp", ((torch.arange(SUB_HOP) + 1) / SUB_HOP)[:, None], persistent=False)
        self.noise_in = nn.Linear(n_noise, Cs)
        self.sample_blocks = nn.ModuleList(
            ComplexGatedBlock(Cs, Ns, Hs, SUB_SR, resonators_per_key) for _ in range(ns))
        self.out_norm = nn.RMSNorm(Cs)
        self.out = nn.Linear(Cs, n_ch * M)          # [ch0 band0..2, ch1 band0..2]
        with torch.no_grad():
            self.out.weight *= 0.1
        self.pqmf = PQMF(M)

    def initial_state(self, B, dev):
        z = lambda n: torch.zeros(B, n, dtype=torch.complex64, device=dev)
        return ([z(self.Nf) for _ in self.frame_blocks] + [z(self.Ns) for _ in self.sample_blocks]
                + [torch.zeros(B, self.up.out_features, device=dev)])

    def _run(self, blk, x, h0):
        if self.checkpoint and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(blk, x, h0, use_reentrant=False)
        return blk(x, h0)

    def forward(self, frames, noise=None, states=None):
        """frames [B, F, n_ch, n_bins] (normalized) -> sub-bands [B, n_ch, M, F*32]
        (float32), new states. Turn them into audio with `synth`."""
        B, nF = frames.shape[:2]
        if states is None:
            states = self.initial_state(B, frames.device)
        if noise is None:
            noise = torch.randn(B, nF * SUB_HOP, self.n_noise, device=frames.device)
        new = []
        x = self.frame_stem(frames.flatten(2))
        for blk, h0 in zip(self.frame_blocks, states[:self.nf]):
            x, h = self._run(blk, x, h0)
            new.append(h)
        cur = self.up(self.frame_norm(x))                                   # [B, F, Cs]
        prev = torch.cat([states[-1][:, None].to(cur.dtype), cur[:, :-1]], 1)
        x = prev[:, :, None] + self.ramp.to(cur.dtype) * (cur - prev)[:, :, None]
        x = x.reshape(B, nF * SUB_HOP, -1) + self.noise_in(noise.to(x.dtype))
        for blk, h0 in zip(self.sample_blocks, states[self.nf:-1]):
            x, h = self._run(blk, x, h0)
            new.append(h)
        new.append(cur[:, -1].float())
        s = self.out(self.out_norm(x)).float()                              # [B, n, n_ch*M]
        return s.view(B, -1, self.n_ch, M).permute(0, 2, 3, 1), new

    def synth(self, sub, causal=False):
        """sub-bands [B, n_ch, M, n] -> audio [B, n_ch, n*M]. causal=False in
        training (aligned with the input); the C++ engine runs the causal one."""
        B, C, m, n = sub.shape
        with torch.autocast("cuda", enabled=False):
            return self.pqmf.synthesis(sub.reshape(B * C, m, n).float(), causal=causal).view(B, C, n * m)

    @torch.no_grad()
    def from_vocoder16(self, sd):
        """Copy the sample-rate part of a 16 kHz gan.Vocoder state dict; its
        one output goes to band 0 of every channel, bands 1-2 start at zero."""
        own = self.state_dict()
        copied = 0
        for k, v in sd.items():
            if k.startswith(("sample_blocks.", "noise_in.", "out_norm.")) and k in own and own[k].shape == v.shape:
                own[k].copy_(v)
                copied += 1
        w, b = own["out.weight"], own["out.bias"]
        w.zero_(); b.zero_()
        for c in range(self.n_ch):
            w[c * M] = sd["out.weight"][0]
            b[c * M] = sd["out.bias"][0]
        return copied + 2


def norm_frames48(bank, audio, chunk=4):
    """audio [B, n_ch, T] -> normalized frames [B, T // HOP, n_ch, n_bins]."""
    B, C, T = audio.shape
    f = bank.frames(audio.reshape(B * C, T), chunk)
    return ((f - NORM_MEAN) / NORM_STD).view(B, C, -1, f.shape[-1]).transpose(1, 2)


# ----------------------------------------------------------------------------
# Losses on 48 kHz stereo [B, 2, T]
# ----------------------------------------------------------------------------

STFT_SIZES48 = (768, 1536, 3072, 6144, 12288, 24576)     # 3x gan.STFT_SIZES: same durations


def lrms(x):
    """[B, 2, T] -> [4B, T]: L, R, M, S as separate clips."""
    m, s = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    return torch.cat([x[:, 0], x[:, 1], m, s], 0)


def band_loss48(y, x):
    """Third-octave bands 250 Hz - 20 kHz, 8 ms frames, on [N, T]."""
    with torch.autocast("cuda", enabled=False):
        return _band_l1(y, x, 1536, 384, SR, 250.0, 20000.0, 3)


def low_band_loss48(y, x):
    """Half-octave bands 31-250 Hz, 64 ms frames, on [N, T]."""
    with torch.autocast("cuda", enabled=False):
        return _band_l1(y, x, 12288, 3072, SR, 31.25, 250.0, 2)


def stereo_losses(bank, y, x, warm_gen, warm_real, w_band=True, w_low=True):
    """y, x [B, 2, T]: generated / real. warm_*: [B, 2, W] audio before them
    (filter-bank warm-up). Returns dict of losses (natural log units)."""
    Y, X = lrms(y), lrms(x)
    l1, sc = stft_loss(Y, X, STFT_SIZES48)
    out = dict(l1=l1, sc=sc)
    B = y.shape[0]
    flat = lambda a: a.reshape(B * 2, -1)
    out["bank"] = bank_loss(bank, flat(warm_gen), flat(y), flat(warm_real), flat(x))
    if w_band:
        out["band"] = band_loss48(Y, X)
    if w_low:
        out["low"] = low_band_loss48(Y[:2 * B], X[:2 * B])
    return out


def Discriminators48():
    """MPD (waveform, periods in samples) + MRD at 3x the 16 kHz resolutions."""
    return Discriminators(resolutions=((1536, 384), (3072, 768), (6144, 1536), (12288, 1536)))


def bank48():
    return LogBank(**BANK48)
