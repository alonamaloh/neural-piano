"""KeyNet2: per-key stage 1 with excitable strings (MIDI -> log filter-bank frames).

Three sources, all summed as POWER (so adding a key or a pedal press can never
lower a bin), then log:

  1. Hammer path (as KeyNet): one small causal net per struck key, batched,
     seeing only its own features, the pedals, its key vector and the year.
     Outputs a spectrum relative to its fundamental (per channel) and the
     amplitudes of N_KNOCK shared "knock" spectra at absolute frequencies.
  2. Body path: a tiny frame-rate net that sees only the 3 pedals and their
     changes, driving the same knock spectra (pedal thud, damper thump).
  3. String bank: every key (struck or not) has N_PARTIALS partials, each a
     one-number energy resonator driven by the soundboard:

        s[t] = a s[t-1] + (1 - a_free) g E_k[t-1](bin of the partial)

     E = power of sources 1 and 2 (mono), one frame late; E_k leaves out key
     k's own hammer sound and knocks, so the hammer path alone is the struck
     string's own sound and the bank is only what other sources excite. The decay a blends
     a learned "damped" and "free" decay time by the damper lift,
        lift = max(key held, sigmoid((sustain - c) / w)),
     so a key held silently, or the sustain pedal, lets the strings ring in
     sympathy. A free string settles at g E; a damped one far lower (its
     energy leaks out before it builds up), so lifting a damper never lowers
     the output. Partials sit at h f0 sqrt(1 + B h^2) (learned inharmonicity B
     per key). g <= 1 and E excludes the strings' own output: no feedback loop,
     stable by construction (string -> string -> string chains are left out).
     Each key has a learned gain per output channel (stereo image).
     Not modelled: the sostenuto pedal's latch.

  x[c, bin] = log( hammer + knock + strings + e^{3 floor[c, bin]} ) / 3 + eq_year[c, bin]

Shapes: n_ch = 1 -> output [B, T, n_bins] (drop-in for KeyNet); n_ch > 1 ->
[B, T, n_ch, n_bins]. Units as KeyNet: x = (L + 16) / 3, power = e^{3x}.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from keynet import KEY_IN, N_KNOCK, N_REL, REL_LO, key_inputs
from logbank import N_BINS
from model import ComplexGatedBlock, linear_scan

N_PARTIALS = 12
FIRST_UNDAMPED = 69          # about F#6 and up: no dampers on most grands


class KeyNet2(nn.Module):
    # physical parameters: stage1.py exempts them from weight decay
    NO_DECAY = ("knock", "floor", "log_B", "sym_gain", "log_tau_free", "log_tau_damp", "pan", "ped_c", "ped_logw")

    def __init__(self, C=96, N=96, H=192, n_blocks=4, emb=16, years=(), n_bins=N_BINS, n_ch=1,
                 frame_sr=200, n_partials=N_PARTIALS, Cb=32, n_body=2, checkpoint=True, **_):
        super().__init__()
        self.checkpoint, self.N, self.C, self.Cb = checkpoint, N, C, Cb
        self.n_bins, self.n_ch, self.P, self.frame_sr = n_bins, n_ch, n_partials, frame_sr
        self.years = list(years)
        ny = max(1, len(self.years))
        # 1. hammer path
        self.key_emb = nn.Embedding(88, emb)
        self.year_in = nn.Embedding(ny, emb)
        nn.init.zeros_(self.year_in.weight)
        self.stem = nn.Linear(KEY_IN + 2 * emb, C)
        self.blocks = nn.ModuleList(
            ComplexGatedBlock(C, N, H, frame_sr, resonators_per_key=0, fader_tau=(0.01, 20.0))
            for _ in range(n_blocks))
        self.norm = nn.RMSNorm(C)
        self.out = nn.Linear(C, n_ch * N_REL + N_KNOCK)
        with torch.no_grad():
            self.out.weight.mul_(0.1)
            self.out.bias.fill_(-1.0)
        self.knock = nn.Parameter(torch.full((n_ch, N_KNOCK, n_bins), -1.0) + 0.1 * torch.randn(n_ch, N_KNOCK, n_bins))
        self.floor = nn.Parameter(torch.full((n_ch, n_bins), -1.0))
        self.eq = nn.Embedding(ny, n_ch * n_bins)
        nn.init.zeros_(self.eq.weight)
        rel = torch.arange(N_REL) - REL_LO
        self.register_buffer("abs_index", 2 * torch.arange(88)[:, None] + rel[None, :] + REL_LO)
        # 2. body path (pedals only)
        self.body_stem = nn.Linear(6, Cb)
        self.body_blocks = nn.ModuleList(
            ComplexGatedBlock(Cb, Cb, 2 * Cb, frame_sr, resonators_per_key=0, fader_tau=(0.005, 2.0))
            for _ in range(n_body))
        self.body_norm = nn.RMSNorm(Cb)
        self.body_out = nn.Linear(Cb, N_KNOCK)
        with torch.no_grad():
            self.body_out.weight.mul_(0.1)
            self.body_out.bias.fill_(-3.0)          # starts quiet
        # 3. string bank
        P = n_partials
        h = torch.arange(1, P + 1, dtype=torch.float32)
        self.register_buffer("harm", h)
        self.log_B = nn.Parameter(torch.linspace(math.log(2e-4), math.log(5e-3), 88))
        self.sym_gain = nn.Parameter(torch.full((88, P), -5.0))             # g = sigmoid: about -22 dB
        tau_free = torch.linspace(math.log(1.5), math.log(0.15), 88)[:, None] - 0.5 * torch.log(h)[None]
        tau_damp = torch.full((88, P), math.log(0.03))
        tau_damp[FIRST_UNDAMPED:] = tau_free[FIRST_UNDAMPED:]
        self.log_tau_free = nn.Parameter(tau_free)                          # power decay time constants (s)
        self.log_tau_damp = nn.Parameter(tau_damp)
        self.ped_c = nn.Parameter(torch.tensor(0.5))
        self.ped_logw = nn.Parameter(torch.tensor(math.log(0.1)))
        self.pan = nn.Parameter(torch.zeros(88, n_ch))                      # log gain per channel

    # ------------------------------------------------------------------ helpers

    def year_index(self, year):
        return self.years.index(str(year))

    def initial_state(self, B, dev):
        z = lambda n, m: torch.zeros(n, m, dtype=torch.complex64, device=dev)
        return ([z(B * 88, self.N) for _ in self.blocks] + [z(B, self.Cb) for _ in self.body_blocks]
                + [z(B, 88 * self.P),                                     # string energies
                   torch.zeros(B, 88 * self.P, device=dev),               # each partial's drive, previous frame
                   torch.zeros(B, 3, device=dev)])                        # previous pedal values

    def _run(self, blk, x, h0, keep=None):
        if self.checkpoint and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(blk, x, h0, keep, use_reentrant=False)
        return blk(x, h0, keep)

    def partial_bins(self):
        """Fractional absolute bin of every partial [88, P] (2 bins per semitone)."""
        B = torch.exp(self.log_B)[:, None]
        h = self.harm[None]
        return (2 * torch.arange(88, device=h.device)[:, None] + 24 * torch.log2(h)
                + 12 * torch.log2(1 + B * h ** 2))

    # ------------------------------------------------------------------ forward

    def forward(self, feats, states=None, year=None):
        """feats [B, T, 355] -> normalized log power, new states (None when training)."""
        B, T, _ = feats.shape
        dev, nc, nb, P = feats.device, self.n_ch, self.n_bins, self.P
        streaming = states is not None
        feats = feats.float()
        kin, has = key_inputs(feats)
        nh, nbd = len(self.blocks), len(self.body_blocks)
        new = []

        pos = self.partial_bins()                                                         # [88, P]
        i0 = pos.detach().floor().long().clamp(0, nb - 2)
        w = (pos - i0).clamp(0, 1)

        # 1. hammer path -> per-channel absolute power [B, T, nc, nb] and knock amplitudes [B, T, J]
        W = nb + N_REL
        own = torch.zeros(B, 88, T, P, device=dev)       # each key's own hammer + knock power at its partials
        if streaming:
            pairs = torch.stack(torch.meshgrid(torch.arange(B, device=dev), torch.arange(88, device=dev),
                                               indexing="ij"), -1).reshape(-1, 2)
        else:
            pairs = has.any(1).nonzero()
        bi, ki = pairs[:, 0], pairs[:, 1]
        Pk = len(bi)
        hammer = torch.zeros(B, T, nc, nb, device=dev)
        kamp = torch.zeros(B, T, N_KNOCK, device=dev)
        if Pk:
            x = kin[bi, :, ki]
            yv = self.year_in(year[bi]) if (year is not None and self.years) else \
                torch.zeros(Pk, self.year_in.embedding_dim, device=dev)
            x = torch.cat([x, self.key_emb(ki)[:, None].expand(Pk, T, -1), yv[:, None].expand(Pk, T, -1)], -1)
            x = self.stem(x)
            act = has[bi, :, ki]
            for i, blk in enumerate(self.blocks):
                h0 = states[i] if streaming else torch.zeros(Pk, self.N, dtype=torch.complex64, device=dev)
                x, h = self._run(blk, x, h0, act)
                new.append(h)
            o = self.out(self.norm(x)).float().clamp(max=8.0)
            m = act.float()[..., None]
            rel = (torch.exp(3.0 * o[..., :nc * N_REL]) * m).view(Pk, T, nc, N_REL)
            idx = ((bi[:, None, None] * nc + torch.arange(nc, device=dev)[None, :, None]) * W
                   + self.abs_index[ki][:, None, :])                                    # [Pk, nc, N_REL]
            idx = idx.reshape(1, -1).expand(T, -1)
            flat = torch.zeros(T, B * nc * W, device=dev).scatter_add(1, idx, rel.permute(1, 0, 2, 3).reshape(T, -1))
            hammer = flat.view(T, B, nc, W).permute(1, 0, 2, 3)[..., REL_LO:REL_LO + nb]
            amp = torch.exp(3.0 * o[..., nc * N_REL:]) * m                               # [Pk, T, J]
            kamp = kamp.index_add(0, bi, amp)
            with torch.autocast(device_type=dev.type, enabled=False):
                relm = rel.sum(2)                                                         # mono [Pk, T, N_REL]
                ri = (i0[ki] - 2 * ki[:, None] + REL_LO).clamp(0, N_REL - 2)              # [Pk, P]
                wk = w[ki]
                g0 = relm.gather(2, ri[:, None].expand(Pk, T, P))
                g1 = relm.gather(2, (ri + 1)[:, None].expand(Pk, T, P))
                kspec = torch.exp(3.0 * self.knock).sum(0)                                # [J, nb]
                kp = kspec[:, i0] * (1 - w) + kspec[:, i0 + 1] * w                        # [J, 88, P]
                own_k = g0 * (1 - wk[:, None]) + g1 * wk[:, None] + torch.einsum("ptj,jph->pth", amp, kp[:, ki])
                own = own.index_put((bi, ki), own_k)
        elif streaming:
            new += [states[i] for i in range(nh)]

        # 2. body path: pedals and their per-frame change
        ped = feats[..., 352:355]
        prev_ped = states[nh + nbd + 2][:, None] if streaming else ped[:, :1]
        dped = ped - torch.cat([prev_ped, ped[:, :-1]], 1)
        xb = self.body_stem(torch.cat([ped, 4.0 * dped], -1))
        for i, blk in enumerate(self.body_blocks):
            h0 = states[nh + i] if streaming else torch.zeros(B, self.Cb, dtype=torch.complex64, device=dev)
            xb, h = self._run(blk, xb, h0)
            new.append(h)
        kamp = kamp + torch.exp(3.0 * self.body_out(self.body_norm(xb)).float().clamp(max=8.0))
        knock = torch.einsum("btj,cjn->btcn", kamp, torch.exp(3.0 * self.knock))       # [B, T, nc, nb]

        # 3. string bank, driven by last frame's soundboard power (mono)
        with torch.autocast(device_type=dev.type, enabled=False):
            E = (hammer + knock).sum(2)                                                   # [B, T, nb]
            valid = (pos < nb - 1).float()
            flat_i = i0.reshape(-1)
            e = (E[..., flat_i] * (1 - w).reshape(-1) + E[..., flat_i + 1] * w.reshape(-1))     # [B, T, 88 P]
            e = (e - own.permute(0, 2, 1, 3).reshape(B, T, 88 * P)).clamp(min=0)               # others only
            prev = states[nh + nbd + 1][:, None] if streaming else torch.zeros_like(e[:, :1])
            e_last = e[:, -1]
            e = torch.cat([prev, e[:, :-1]], 1)                                                # one frame late
            sus = torch.sigmoid((ped[..., :1] - self.ped_c) / torch.exp(self.ped_logw))     # [B, T, 1]
            lift = torch.maximum(feats[..., 88:176], sus)                                    # [B, T, 88]
            log_tau = (self.log_tau_damp + lift[..., None] * (self.log_tau_free - self.log_tau_damp))
            log_a = -1.0 / (torch.exp(log_tau) * self.frame_sr)                              # [B, T, 88, P]
            g = torch.sigmoid(self.sym_gain) * valid
            log_a_free = -1.0 / (torch.exp(self.log_tau_free) * self.frame_sr)            # [88, P]
            drive = (-torch.expm1(log_a_free)) * g * e.view(B, T, 88, P)
            s0 = states[nh + nbd] if streaming else torch.zeros(B, 88 * P, dtype=torch.complex64, device=dev)
            s = linear_scan(torch.complex(log_a.reshape(B, T, -1), torch.zeros_like(log_a.reshape(B, T, -1))),
                            torch.complex(drive.reshape(B, T, -1), torch.zeros_like(drive.reshape(B, T, -1))), s0)
            new += [s[:, -1], e_last, ped[:, -1]]
            sv = s.real.clamp(min=0).view(B, T, 88, P)[..., None] * torch.exp(self.pan)[:, None, :]   # [B,T,88,P,nc]
            sv = sv.permute(0, 1, 4, 2, 3).reshape(B, T, nc, 88 * P)
            strings = torch.zeros(B, T, nc, nb, device=dev)
            strings = strings.index_add(3, flat_i, sv * (1 - w).reshape(-1)).index_add(3, flat_i + 1, sv * w.reshape(-1))

            power = hammer + knock + strings + torch.exp(3.0 * self.floor)
            xo = torch.log(power) / 3.0
            if year is not None and self.years:
                xo = xo + self.eq(year).view(B, 1, nc, nb)
        if nc == 1:
            xo = xo[:, :, 0]
        return xo, (new if streaming else None)
