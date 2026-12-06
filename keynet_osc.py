"""KeyNetOsc: KeyNet2 whose strings are explicit partials (step 3 of design/oscillator_vocoder.md).

Like KeyNet2 (hammer path per struck key, body path for the pedals, string
bank for sympathetic ringing, everything summed as power), with these
changes:

  - Partials at exact frequencies. Every key has P partials at
        f[k,h] = h f0[k] sqrt(1 + B[k] h^2),
    f0 and B starting from the measured tables (data/tuning, analysis/
    fit_tuning.py) with small learned corrections. A partial of power q puts
    q |H_b(f)|^2 into bank bin b, the bank's exact response (checked against
    LogBank to 3 digits), so partials are not snapped to half-semitone bins.
  - The struck string's partials come from the hammer path directly: it
    outputs P partial powers per key and frame, besides its noise spectrum and
    knock amplitudes. The noise spectrum is smooth (control points every 4
    semitones, interpolated), so it cannot draw partial peaks: those must go
    through the partials.
  - The string bank (sympathetic) works on the same partials and adds to the
    same partial powers.
  - Stereo: per key and channel gain (as KeyNet2) plus a per-partial
    correction.

Outputs (forward with parts=True): besides the predicted frames, the partial
powers per channel [B, T, nc, 88, P] (model units: q = e^16 A^2 / 4 for a
cosine of amplitude A, so A = 2 sqrt(q e^-16)), the partial frequencies per
year, and the residual (noise) frames: what the oscillator renderer and the
residual net need.

Units as KeyNet2: x = (log bank power + 16) / 3, model power = e^{3x}.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from keynet import KEY_IN, N_KNOCK, key_inputs
from logbank import BANK48, poles
from model import ComplexGatedBlock, linear_scan

N_PARTIALS = 32
FIRST_UNDAMPED = 69
F_MAX = 20000.0
NOISE_STEP = 8                     # bins between noise control points (4 semitones)
NOISE_LO, NOISE_HI = 8, 148        # noise spectrum relative to the fundamental: -4 .. +74 semitones
N_NOISE = (NOISE_LO + NOISE_HI) // NOISE_STEP + 1
ET = 440.0 * 2 ** ((np.arange(88) - 48) / 12)


SMD_LABEL = "3000"                 # the Saarland Music Data piano, as a "year" (data/smd48, analysis/smd_tables.py)


def load_tuning(path="data/tuning/tuning_smooth.npz", years=()):
    """Pooled cents [88], cents per year [ny, 88], B [88], log B scale per year [ny] (SMD: its own measured tables)."""
    t = np.load(path)
    ty = [str(int(y)) for y in t["years"]]
    smd = np.load("data/tuning/smd_tables.npz") if SMD_LABEL in years else None
    def row(y):
        if y == SMD_LABEL: return smd["cents"]
        return t["cents_year"][ty.index(y)] if y in ty else t["cents"]
    cy = np.stack([row(y) for y in years]) if years else t["cents"][None]
    bs = np.array([float(np.log(np.median(smd["B"] / t["B"]))) if y == SMD_LABEL else 0.0 for y in years]) if years \
        else np.zeros(1)
    return t["cents"], cy, t["B"], bs


class KeyNetOsc(nn.Module):
    NO_DECAY = ("knock", "floor", "log_B", "cents_corr", "sym_gain", "log_tau_free", "log_tau_damp",
                "pan", "pan_p", "pan_year", "ped_c", "ped_logw", "room_logrt", "room_logr")

    def __init__(self, C=96, N=96, H=192, n_blocks=4, emb=16, years=(), n_bins=BANK48["n_bins"], n_ch=2,
                 frame_sr=500, n_partials=N_PARTIALS, Cb=32, n_body=2, sr=48000, room=False, checkpoint=True, **_):
        super().__init__()
        self.checkpoint, self.N, self.C, self.Cb = checkpoint, N, C, Cb
        self.n_bins, self.n_ch, self.P, self.frame_sr, self.sr = n_bins, n_ch, n_partials, frame_sr, sr
        self.years = list(years)
        ny = max(1, len(self.years))
        P = n_partials
        # bank poles, for the exact response of a bin to a partial
        p = poles(sr, n_bins)
        self.register_buffer("bank_a", p.to(torch.complex64))
        self.register_buffer("bank_g", (1 - p.abs()).to(torch.float32))
        # tuning: measured tables + learned corrections
        cents, cents_y, Bt, b_scale = load_tuning(years=self.years)
        self.register_buffer("B_year", torch.tensor(b_scale, dtype=torch.float32), persistent=False)   # log scale of B
        self.register_buffer("et", torch.tensor(ET, dtype=torch.float32))
        self.register_buffer("cents", torch.tensor(cents, dtype=torch.float32))
        self.register_buffer("cents_year", torch.tensor(cents_y, dtype=torch.float32))
        self.cents_corr = nn.Parameter(torch.zeros(88))
        self.log_B = nn.Parameter(torch.tensor(np.log(Bt), dtype=torch.float32))
        self.register_buffer("harm", torch.arange(1, P + 1, dtype=torch.float32))
        # 1. hammer path
        self.key_emb = nn.Embedding(88, emb)
        self.year_in = nn.Embedding(ny, emb)
        nn.init.zeros_(self.year_in.weight)
        self.stem = nn.Linear(KEY_IN + 2 * emb, C)
        self.blocks = nn.ModuleList(
            ComplexGatedBlock(C, N, H, frame_sr, resonators_per_key=0, fader_tau=(0.01, 20.0))
            for _ in range(n_blocks))
        self.norm = nn.RMSNorm(C)
        self.out = nn.Linear(C, n_ch * N_NOISE + N_KNOCK + P)
        with torch.no_grad():
            self.out.weight.mul_(0.1)
            self.out.bias.fill_(-1.5)                                    # many keys overlap: start quiet
        self.knock = nn.Parameter(torch.full((n_ch, N_KNOCK, n_bins), -1.0) + 0.1 * torch.randn(n_ch, N_KNOCK, n_bins))
        self.floor = nn.Parameter(torch.full((n_ch, n_bins), -1.0))
        self.eq = nn.Embedding(ny, n_ch * n_bins)
        nn.init.zeros_(self.eq.weight)
        # noise control points -> relative bins (linear interpolation matrix) -> absolute bins
        rel = np.arange(NOISE_LO + NOISE_HI) - NOISE_LO
        cp = np.arange(N_NOISE) * NOISE_STEP - NOISE_LO
        Mi = np.zeros((N_NOISE, len(rel)), np.float32)
        for j, r in enumerate(rel):
            i = min(int((r - cp[0]) // NOISE_STEP), N_NOISE - 2)
            t = (r - cp[i]) / NOISE_STEP
            Mi[i, j], Mi[i + 1, j] = 1 - t, t
        self.register_buffer("noise_interp", torch.tensor(Mi))
        self.register_buffer("abs_index", 2 * torch.arange(88)[:, None] + torch.tensor(rel)[None, :] + NOISE_LO)
        # 2. body path (pedals only)
        self.body_stem = nn.Linear(6, Cb)
        self.body_blocks = nn.ModuleList(
            ComplexGatedBlock(Cb, Cb, 2 * Cb, frame_sr, resonators_per_key=0, fader_tau=(0.005, 2.0))
            for _ in range(n_body))
        self.body_norm = nn.RMSNorm(Cb)
        self.body_out = nn.Linear(Cb, N_KNOCK)
        with torch.no_grad():
            self.body_out.weight.mul_(0.1)
            self.body_out.bias.fill_(-3.0)
        # 3. string bank (sympathetic)
        h = self.harm
        self.sym_gain = nn.Parameter(torch.full((88, P), -5.0))
        tau_free = torch.linspace(math.log(1.5), math.log(0.15), 88)[:, None] - 0.5 * torch.log(h)[None]
        tau_damp = torch.full((88, P), math.log(0.03))
        tau_damp[FIRST_UNDAMPED:] = tau_free[FIRST_UNDAMPED:]
        self.log_tau_free = nn.Parameter(tau_free)
        self.log_tau_damp = nn.Parameter(tau_damp)
        self.ped_c = nn.Parameter(torch.tensor(0.5))
        self.ped_logw = nn.Parameter(torch.tensor(math.log(0.1)))
        self.pan = nn.Parameter(torch.zeros(88, n_ch))
        self.pan_p = nn.Parameter(torch.zeros(88, P, n_ch))
        self.pan_year = nn.Parameter(torch.zeros(ny, 88, n_ch))           # per-year balance (microphone setup)
        # 4. room (optional): the predicted partials and noise are DRY; the frames the model is trained on are
        #    wet = dry + a hall tail: per bin, a one-pole energy decay (time to -60 dB = RT60) fed by the dry power.
        #    RT60 and the tail's level are smooth across frequency (ROOM_K knots, log-frequency), per year and
        #    channel, starting from the decays measured after key releases (analysis/fit_reverb.py).
        self.room = room
        if room:
            K = 12
            fk = np.geomspace(40.0, 20000.0, K)
            fb = 27.5 * 2 ** (np.arange(n_bins) / 24)
            Mi = np.zeros((K, n_bins), np.float32)
            lk = np.log(fk)
            for b, f in enumerate(np.log(fb)):
                i = int(np.clip(np.searchsorted(lk, f) - 1, 0, K - 2))
                t = float(np.clip((f - lk[i]) / (lk[i + 1] - lk[i]), 0, 1))
                Mi[i, b], Mi[i + 1, b] = 1 - t, t
            self.register_buffer("room_interp", torch.tensor(Mi))
            rt0 = np.full((ny, K), 1.9)
            try:
                ev = np.load("data/tuning/reverb_events.npz")
                Rv, bands = ev["R"], ev["bands"]
                if SMD_LABEL in self.years:
                    Rv = np.concatenate([Rv, np.load("data/tuning/smd_tables.npz")["reverb"]])
                centers = np.sqrt(bands[:, 0] * bands[:, 1])
                for yi, y in enumerate(self.years or ["0"]):
                    m = Rv[:, 0] == int(y)
                    med = [np.nanmedian(Rv[m, 3 + j]) if np.isfinite(Rv[m, 3 + j]).sum() > 5 else np.nan for j in range(len(bands))]
                    for k, f in enumerate(fk):
                        j = int(np.argmin(np.abs(np.log(centers) - np.log(f))))
                        v = med[j] if np.isfinite(med[j]) else 1.9
                        rt0[yi, k] = float(np.clip(v, 0.8, 4.0))
            except (FileNotFoundError, KeyError):
                pass
            self.room_logrt = nn.Parameter(torch.tensor(np.log(rt0), dtype=torch.float32)[:, None].repeat(1, n_ch, 1))
            # tail level as log of g / (1 - a): the steady-state tail-to-dry power ratio; starts at 0.3 (-5 dB)
            self.room_logr = nn.Parameter(torch.full((ny, n_ch, K), math.log(0.3)))

    def room_params(self, year, B, dev):
        """Per-bin decay per frame a and feed gain g: [B, nc, nb] each."""
        y = year if year is not None else torch.zeros(B, dtype=torch.long, device=dev)
        rt = torch.exp(self.room_logrt[y] @ self.room_interp)                    # [B, nc, nb] seconds
        a = torch.exp(-13.8155 / (rt * self.frame_sr))                            # power falls 60 dB in rt
        g = torch.exp(self.room_logr[y] @ self.room_interp) * (1 - a)
        return a, g

    # ------------------------------------------------------------------ helpers

    def year_index(self, year):
        return self.years.index(str(year))

    def initial_state(self, B, dev):
        z = lambda n, m: torch.zeros(n, m, dtype=torch.complex64, device=dev)
        return ([z(B * 88, self.N) for _ in self.blocks] + [z(B, self.Cb) for _ in self.body_blocks]
                + [z(B, 88 * self.P), torch.zeros(B, 88 * self.P, device=dev), torch.zeros(B, 3, device=dev)]
                + ([z(B, self.n_ch * self.n_bins)] if self.room else []))

    def _run(self, blk, x, h0, keep=None):
        if self.checkpoint and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(blk, x, h0, keep, use_reentrant=False)
        return blk(x, h0, keep)

    def partial_freqs(self, year=None):
        """Hz [88, P] (pooled tuning) or [len(year), 88, P] for year indices."""
        c = self.cents + self.cents_corr if year is None else self.cents_year[year] + self.cents_corr
        f0 = self.et * 2 ** (c / 1200)
        B = torch.exp(self.log_B) if year is None else torch.exp(self.log_B + self.B_year[year][..., None])
        return f0[..., None] * self.harm * torch.sqrt(1 + B[..., None] * self.harm ** 2)

    def response(self, f):
        """Bin power for a partial of model power 1 at its peak: |H_b(f)|^2, [..., n_bins]."""
        z = torch.exp(torch.complex(torch.zeros_like(f), -2 * math.pi * f / self.sr))[..., None]
        return (self.bank_g / (1 - self.bank_a * z).abs()) ** 8

    # ------------------------------------------------------------------ forward

    def forward(self, feats, states=None, year=None, parts=False):
        """feats [B, T, 355] -> normalized log power [B, T, nc, nb], new states (None when training).
        parts=True: also a dict with partial powers, frequencies and the residual frames."""
        B, T, _ = feats.shape
        dev, nc, nb, P = feats.device, self.n_ch, self.n_bins, self.P
        streaming = states is not None
        feats = feats.float()
        kin, has = key_inputs(feats)
        nh, nbd = len(self.blocks), len(self.body_blocks)
        new = []
        with torch.autocast(device_type=dev.type, enabled=False):
            fq = self.partial_freqs()                                   # [88, P]
            valid = (fq < F_MAX).float()
            R = self.response(fq) * valid[..., None]                    # [88, P, nb]
            # sampling position of each partial in the bins (for the sympathetic drive)
            pos = (24 * torch.log2(fq / 27.5)).clamp(0, nb - 1.001)
            i0 = pos.detach().floor().long()
            w = pos - i0

        # 1. hammer path: noise [B, T, nc, nb], knock amplitudes, own partial powers [B, T, 88, P]
        W = nb + NOISE_LO + NOISE_HI
        hp = torch.zeros(B, T, 88, P, device=dev)
        own_noise = torch.zeros(B, 88, T, P, device=dev)
        if streaming:
            pairs = torch.stack(torch.meshgrid(torch.arange(B, device=dev), torch.arange(88, device=dev),
                                               indexing="ij"), -1).reshape(-1, 2)
        else:
            pairs = has.any(1).nonzero()
        bi, ki = pairs[:, 0], pairs[:, 1]
        Pk = len(bi)
        noise = torch.zeros(B, T, nc, nb, device=dev)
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
            with torch.autocast(device_type=dev.type, enabled=False):
                ctrl = o[..., :nc * N_NOISE].view(Pk, T, nc, N_NOISE)
                rel = torch.exp(3.0 * (ctrl @ self.noise_interp)) * m[..., None]          # [Pk, T, nc, NREL]
                idx = ((bi[:, None, None] * nc + torch.arange(nc, device=dev)[None, :, None]) * W
                       + self.abs_index[ki][:, None, :]).reshape(1, -1).expand(T, -1)
                flat = torch.zeros(T, B * nc * W, device=dev).scatter_add(1, idx, rel.permute(1, 0, 2, 3).reshape(T, -1))
                noise = flat.view(T, B, nc, W).permute(1, 0, 2, 3)[..., NOISE_LO:NOISE_LO + nb]
                amp = torch.exp(3.0 * o[..., nc * N_NOISE:nc * N_NOISE + N_KNOCK]) * m       # [Pk, T, J]
                kamp = kamp.index_add(0, bi, amp)
                q = torch.exp(3.0 * o[..., -P:]) * m * valid[ki][:, None]                    # [Pk, T, P]
                hp = hp.permute(0, 2, 1, 3).index_put((bi, ki), q).permute(0, 2, 1, 3)
                # own noise + knocks at this key's partials (left out of its sympathetic drive)
                relm = rel.sum(2)
                ri = (i0[ki] - 2 * ki[:, None] + NOISE_LO).clamp(0, NOISE_LO + NOISE_HI - 2)
                wk = w[ki]
                g0 = relm.gather(2, ri[:, None].expand(Pk, T, P))
                g1 = relm.gather(2, (ri + 1)[:, None].expand(Pk, T, P))
                kspec = torch.exp(3.0 * self.knock).sum(0)                                   # [J, nb]
                kp = kspec[:, i0] * (1 - w) + kspec[:, (i0 + 1).clamp(max=nb - 1)] * w      # [J, 88, P]
                own_k = g0 * (1 - wk[:, None]) + g1 * wk[:, None] + torch.einsum("ptj,jph->pth", amp, kp[:, ki])
                own_noise = own_noise.index_put((bi, ki), own_k)
        elif streaming:
            new += [states[i] for i in range(nh)]

        # 2. body path
        ped = feats[..., 352:355]
        prev_ped = states[nh + nbd + 2][:, None] if streaming else ped[:, :1]
        dped = ped - torch.cat([prev_ped, ped[:, :-1]], 1)
        xb = self.body_stem(torch.cat([ped, 4.0 * dped], -1))
        for i, blk in enumerate(self.body_blocks):
            h0 = states[nh + i] if streaming else torch.zeros(B, self.Cb, dtype=torch.complex64, device=dev)
            xb, h = self._run(blk, xb, h0)
            new.append(h)
        kamp = kamp + torch.exp(3.0 * self.body_out(self.body_norm(xb)).float().clamp(max=8.0))

        prev = states[nh + nbd + 1][:, None] if streaming else torch.zeros(B, 1, 88 * P, device=dev)
        s0 = states[nh + nbd] if streaming else torch.zeros(B, 88 * P, dtype=torch.complex64, device=dev)
        eq = self.eq(year).view(B, 1, nc, nb) if (year is not None and self.years) else torch.zeros(1, 1, nc, nb, device=dev)
        pan_y = self.pan_year[year] if (year is not None and self.years) else torch.zeros(B, 88, nc, device=dev)
        room_a = room_g = r0 = None
        if self.room:
            room_a, room_g = self.room_params(year if self.years else None, B, dev)
            r0 = states[nh + nbd + 3] if streaming else torch.zeros(B, nc * nb, dtype=torch.complex64, device=dev)
        args = (kamp, noise, hp, own_noise, ped, feats[..., 88:176], prev, s0, eq, R, valid, i0, w, pan_y, room_a, room_g, r0)
        if self.checkpoint and torch.is_grad_enabled():
            xo, s_last, e_last, qc, resid, mech, r_last = torch.utils.checkpoint.checkpoint(self._tail, *args, use_reentrant=False)
        else:
            xo, s_last, e_last, qc, resid, mech, r_last = self._tail(*args)
        new += [s_last, e_last, ped[:, -1]] + ([r_last] if self.room else [])
        out = xo[:, :, 0] if nc == 1 else xo
        if not parts:
            return out, (new if streaming else None)
        # the year's EQ (learned on the frames) also applies to the partials, at their own frequency
        with torch.autocast(device_type=dev.type, enabled=False):
            eqf = eq.expand(B, 1, nc, nb)[:, 0]                                       # [B, nc, nb]
            flat_i = i0.reshape(-1)
            eq_p = (eqf[..., flat_i] * (1 - w).reshape(-1) + eqf[..., (flat_i + 1).clamp(max=nb - 1)] * w.reshape(-1))
            eq_gain = torch.exp(3.0 * eq_p).view(B, nc, 88, P)
        info = dict(q=qc.permute(0, 1, 4, 2, 3) * eq_gain[:, None], resid=torch.log(resid) / 3.0 + eq,
                    mech=torch.log(mech + 1e-30) / 3.0 + eq,                                 # key noise + knocks (no floor)
                    floor=(self.floor / 1.0)[None, None].expand(B, 1, nc, nb) + eq,          # steady floor, normalized units
                    freqs=self.partial_freqs(year) if year is not None else self.partial_freqs(), valid=valid)
        if self.room:
            info |= dict(room_a=room_a, room_g=room_g)                                    # the parts above are DRY
        return out, (new if streaming else None), info

    def _tail(self, kamp, noise, hp, own_noise, ped, held, prev, s0, eq, R, valid, i0, w, pan_y,
              room_a=None, room_g=None, r0=None):
        """Knocks, sympathetic string bank, partials -> bins, mix. Checkpointed in training."""
        B, T = kamp.shape[:2]
        nc, nb, P = self.n_ch, self.n_bins, self.P
        with torch.autocast(device_type=kamp.device.type, enabled=False):
            knock = torch.einsum("btj,cjn->btcn", kamp, torch.exp(3.0 * self.knock))       # [B, T, nc, nb]
            hp_bins = hp.reshape(B, T, 88 * P) @ R.reshape(88 * P, nb)                    # mono [B, T, nb]
            # string bank, driven by last frame's soundboard power (mono): hammer noise + knocks + partials
            E = (noise + knock).sum(2) + hp_bins
            flat_i = i0.reshape(-1)
            e = (E[..., flat_i] * (1 - w).reshape(-1) + E[..., (flat_i + 1).clamp(max=nb - 1)] * w.reshape(-1))
            own = own_noise.permute(0, 2, 1, 3) + hp                                        # own partial ~ response 1
            e = (e - own.reshape(B, T, 88 * P)).clamp(min=0)
            e_last = e[:, -1]
            e = torch.cat([prev, e[:, :-1]], 1)
            sus = torch.sigmoid((ped[..., :1] - self.ped_c) / torch.exp(self.ped_logw))
            lift = torch.maximum(held, sus)
            log_tau = (self.log_tau_damp + lift[..., None] * (self.log_tau_free - self.log_tau_damp))
            log_a = -1.0 / (torch.exp(log_tau) * self.frame_sr)
            g = torch.sigmoid(self.sym_gain) * valid
            log_a_free = -1.0 / (torch.exp(self.log_tau_free) * self.frame_sr)
            drive = (-torch.expm1(log_a_free)) * g * e.view(B, T, 88, P)
            s = linear_scan(torch.complex(log_a.reshape(B, T, -1), torch.zeros_like(log_a.reshape(B, T, -1))),
                            torch.complex(drive.reshape(B, T, -1), torch.zeros_like(drive.reshape(B, T, -1))), s0)
            q_all = hp + s.real.clamp(min=0).view(B, T, 88, P)                               # mono partial power
            gain_c = torch.exp(self.pan[None, :, None, :] + self.pan_p[None] + pan_y[:, :, None, :])   # [B, 88, P, nc]
            qc = q_all[..., None] * gain_c[:, None]                                         # [B, T, 88, P, nc]
            part_bins = torch.einsum("btkpc,kpn->btcn", qc, R)                             # [B, T, nc, nb]
            mech = noise + knock
            resid = mech + torch.exp(3.0 * self.floor)
            r_last = None
            if room_a is None:
                xo = torch.log(part_bins + resid) / 3.0 + eq
            else:       # wet = dry + a * X(t-1), X(t) = a X(t-1) + g dry(t)  (the floor is ambient: not reverberated)
                dry = part_bins + mech                                                     # [B, T, nc, nb]
                Bq, Tq = dry.shape[:2]
                la = torch.log(room_a).reshape(Bq, 1, -1).expand(Bq, Tq, -1)
                X = linear_scan(torch.complex(la, torch.zeros_like(la)),
                                torch.complex((room_g[:, None] * dry).reshape(Bq, Tq, -1),
                                              torch.zeros(Bq, Tq, la.shape[-1], device=dry.device)), r0)
                Xr = X.real.reshape(dry.shape)
                tail = Xr - room_g[:, None] * dry
                r_last = X[:, -1]
                xo = torch.log(dry + tail.clamp(min=0) + torch.exp(3.0 * self.floor)) / 3.0 + eq
        return xo, s[:, -1], e_last, qc, resid, mech, r_last
