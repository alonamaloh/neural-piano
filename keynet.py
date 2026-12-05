"""Per-key stage 1 (KeyNet): MIDI -> log filter-bank spectrogram, with no
cross-talk between keys by construction.

Every key runs the same small causal network (complex gated scan blocks at
200 Hz), batched over keys, seeing only:
    its own 4 features (velocity, pressed, time since key-down, since key-up),
    the 3 pedals, its key vector (learned, per key) and the year vector.
It outputs
    o[r]  log power of its string's spectrum on bins RELATIVE to its own
          fundamental (r = -REL_LO .. REL_HI-1; 2 bins per semitone, so the
          pattern of overtones is shifted with the key, as on the log grid),
    a[j]  log amplitudes of J shared "knock/noise" spectra B_j(bin) that sit
          at absolute frequencies (hammer thump, not tied to the pitch).
The frame's power is the SUM over keys (power, not log), plus a learned noise
floor; the result goes back to normalized log power and gets the year's tone
curve added:

  x(bin) = log( sum_k has_k * [ e^{3 o_k(bin - 2k)} + sum_j e^{3 a_kj} e^{3 B_j(bin)} ]
                + e^{3 floor(bin)} ) / 3 + eq_year(bin)

has_k = "key k is held, or was pressed less than 30 s ago"; other keys
contribute exactly nothing. (Normalized units: x = (L+16)/3 with
L the natural log of power, so power = e^{3x} up to a constant.)
"""

import torch
import torch.nn as nn

from logbank import N_BINS
from model import ComplexGatedBlock

FRAME_SR = 200
REL_LO, REL_HI = 8, 140          # relative bins: 4 semitones below .. 70 above the fundamental
N_REL = REL_LO + REL_HI
N_KNOCK = 8
KEY_IN = 4 + 3 + 1               # own features, pedals, pitch position


def key_inputs(feats):
    """[B, T, 355] MIDI features -> per-key inputs [B, T, 88, 8] and active [B, T, 88]."""
    B, T, _ = feats.shape
    own = torch.stack([feats[..., 0:88], feats[..., 88:176], feats[..., 176:264], feats[..., 264:352]], -1)
    ped = feats[..., 352:355][:, :, None, :].expand(B, T, 88, 3)
    pos = torch.linspace(-1, 1, 88, device=feats.device)[None, None, :, None].expand(B, T, 88, 1)
    # active: held down, or pressed within the last 30 s (where t_down saturates at 1);
    # an inactive key contributes nothing (and in streaming its state is reset)
    active = (feats[..., 88:176] > 0.5) | ((feats[..., 0:88] > 0) & (feats[..., 176:264] < 0.999))
    return torch.cat([own, ped, pos], -1), active


class KeyNet(nn.Module):
    def __init__(self, C=96, N=96, H=192, n_blocks=3, emb=16, years=(), checkpoint=True, **_):
        super().__init__()
        self.checkpoint, self.N, self.C = checkpoint, N, C
        self.years = list(years)
        self.key_emb = nn.Embedding(88, emb)
        self.year_in = nn.Embedding(max(1, len(self.years)), emb)
        nn.init.zeros_(self.year_in.weight)
        self.stem = nn.Linear(KEY_IN + 2 * emb, C)
        self.blocks = nn.ModuleList(
            ComplexGatedBlock(C, N, H, FRAME_SR, resonators_per_key=0, fader_tau=(0.01, 20.0))
            for _ in range(n_blocks))
        self.norm = nn.RMSNorm(C)
        self.out = nn.Linear(C, N_REL + N_KNOCK)
        with torch.no_grad():
            self.out.weight.mul_(0.1)
            self.out.bias.fill_(-1.0)
        self.knock = nn.Parameter(torch.full((N_KNOCK, N_BINS), -1.0) + 0.1 * torch.randn(N_KNOCK, N_BINS))
        self.floor = nn.Parameter(torch.full((N_BINS,), -1.0))
        self.eq = nn.Embedding(max(1, len(self.years)), N_BINS)       # tone curve per year
        nn.init.zeros_(self.eq.weight)
        rel = torch.arange(N_REL) - REL_LO
        # absolute bin of relative bin r for key k, shifted by REL_LO so it is >= 0
        self.register_buffer("abs_index", (2 * torch.arange(88)[:, None] + rel[None, :] + REL_LO))

    def year_index(self, year):
        return self.years.index(str(year))

    def initial_state(self, B, dev):
        return [torch.zeros(B * 88, self.N, dtype=torch.complex64, device=dev) for _ in self.blocks]

    def forward(self, feats, states=None, year=None):
        """feats [B, T, 355] -> normalized log power [B, T, N_BINS], new states.
        year: LongTensor [B] (None = index 0's vectors are not used: zeros)."""
        B, T, _ = feats.shape
        dev = feats.device
        kin, has = key_inputs(feats.float())
        if states is None:          # training: only keys pressed somewhere in the clip
            pairs = has.any(1).nonzero()                                   # [P, 2] (b, k)
        else:                       # streaming: all keys, states carried
            pairs = torch.stack(torch.meshgrid(torch.arange(B, device=dev), torch.arange(88, device=dev),
                                               indexing="ij"), -1).reshape(-1, 2)
        bi, ki = pairs[:, 0], pairs[:, 1]
        P = len(bi)
        W = N_BINS + N_REL
        total = torch.zeros(B, T, W, device=dev)
        if P:
            x = kin[bi, :, ki]                                          # [P, T, 8]
            yv = self.year_in(year[bi]) if (year is not None and self.years) else \
                torch.zeros(P, self.year_in.embedding_dim, device=dev)
            x = torch.cat([x, self.key_emb(ki)[:, None].expand(P, T, -1), yv[:, None].expand(P, T, -1)], -1)
            x = self.stem(x)
            act = has[bi, :, ki]                  # [P, T]: a silent key's state is held at zero
            new = []
            for i, blk in enumerate(self.blocks):
                h0 = states[i] if states is not None else torch.zeros(P, self.N, dtype=torch.complex64, device=dev)
                if self.checkpoint and torch.is_grad_enabled():
                    x, h = torch.utils.checkpoint.checkpoint(blk, x, h0, act, use_reentrant=False)
                else:
                    x, h = blk(x, h0, act)
                new.append(h)
            out = self.out(self.norm(x)).float().clamp(max=8.0)        # [P, T, N_REL + N_KNOCK]
            m = act.float()[..., None]                                    # [P, T, 1]
            rel = torch.exp(3.0 * out[..., :N_REL]) * m                   # [P, T, N_REL]
            # sum every key's relative spectrum into its clip's absolute bins
            idx = (bi[:, None] * W + self.abs_index[ki]).reshape(1, -1).expand(T, -1)
            flat = torch.zeros(T, B * W, device=dev).scatter_add(1, idx, rel.permute(1, 0, 2).reshape(T, -1))
            total = flat.view(T, B, W).permute(1, 0, 2)
            kamp = torch.zeros(B, T, N_KNOCK, device=dev).index_add(0, bi, torch.exp(3.0 * out[..., N_REL:]) * m)
            knock = kamp @ torch.exp(3.0 * self.knock)                    # [B, T, N_BINS]
            total = total[..., REL_LO:REL_LO + N_BINS] + knock
        else:
            new = [torch.zeros(0, self.N, dtype=torch.complex64, device=dev) for _ in self.blocks]
            total = total[..., REL_LO:REL_LO + N_BINS]
        power = total + torch.exp(3.0 * self.floor)
        xo = torch.log(power) / 3.0
        if year is not None and self.years:
            xo = xo + self.eq(year)[:, None, :]
        return xo, (new if states is not None else None)
