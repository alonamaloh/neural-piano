"""Audio-side hall reverb for the oscillator piano (item 4 of design/research_plan.md).

The room model of training (keynet_osc.KeyNetOsc with room=True) adds, per bank bin, a tail power
    X(t) = a X(t-1) + g dry(t),   tail(t) = a X(t-1)
to the dry frames. For the partials this is rendered exactly by a second, "wet" oscillator per
partial at the same frequency, whose power follows the tail recursion on that partial's dry power
(a and g taken at the partial's frequency). Each channel's wet oscillator has its own random phase,
which also wanders slowly (a random walk per frame), like a reverberant field. "Reverb" scales the
wet amplitudes. (Tails of the noise parts are rendered by the band-noise generator; not here.)
"""
import math

import numpy as np
import torch
import torch.utils.checkpoint

SR, HOP = 48000, 96


def bins_at(freqs, nb=228):
    pos = (24 * torch.log2(freqs / 27.5)).clamp(0, nb - 1.001)
    i0 = pos.floor().long()
    return i0, pos - i0


def partial_room(room_a, room_g, freqs):
    """room_a/g [B, nc, nb] -> per partial [B, nc, 88, P] (interpolated at the partial's frequency)."""
    i0, w = bins_at(freqs.detach())                               # [B, 88, P]
    B, nc, nb = room_a.shape
    idx0 = i0.reshape(B, 1, -1).expand(B, nc, -1)
    idx1 = (i0 + 1).clamp(max=nb - 1).reshape(B, 1, -1).expand(B, nc, -1)
    ww = w.reshape(B, 1, -1)
    f = lambda x: (x.gather(2, idx0) * (1 - ww) + x.gather(2, idx1) * ww).view(B, nc, *freqs.shape[1:])
    return f(room_a), f(room_g)


def wet_power(q, a, g):
    """q [B, T, nc, 88, P] dry partial power per frame -> tail power per frame (same shape):
    X(t) = a X(t-1) + g q(t), tail(t) = a X(t-1). a, g: per partial, [B, nc, 88, P] (or any shape with that many elements)."""
    from model import linear_scan
    B, T = q.shape[:2]
    a = a.reshape(B, -1).float(); g = g.reshape(B, -1).float()
    qf = q.reshape(B, T, -1).float()
    la = torch.log(a.clamp(min=1e-30))[:, None].expand(B, T, -1).contiguous()
    X = linear_scan(torch.complex(la, torch.zeros_like(la)),
                    torch.complex(g[:, None] * qf, torch.zeros_like(qf)),
                    torch.zeros(B, qf.shape[-1], dtype=torch.complex64, device=q.device)).real
    prev = torch.cat([torch.zeros_like(X[:, :1]), X[:, :-1]], 1)
    return (a[:, None] * prev).reshape(q.shape)


def render_wet(qt, freqs, n_samples, seed=0, wander=0.05, floor=1e-5):
    """Wet oscillators: qt [B, T, nc, 88, P] tail power -> [B, nc, n_samples].
    Amplitude 2 sqrt(qt e^-16), interpolated between frame centres; phase random per channel,
    plus a random walk of std `wander` radians per frame."""
    B, T, nc, K, P = qt.shape
    A = 2 * torch.sqrt(qt * math.exp(-16.0) + 1e-20).permute(0, 3, 4, 2, 1).reshape(B, K * P, nc, T)
    f = freqs.detach().reshape(B, K * P)
    gen = torch.Generator(device=qt.device).manual_seed(seed)
    out = torch.zeros(B, nc, n_samples, device=qt.device)
    n = torch.arange(n_samples, device=qt.device, dtype=torch.float64)
    pos = ((n + 0.5) / HOP - 0.5).clamp(0, T - 1)
    i0 = pos.floor().long().clamp(max=T - 2); wt = (pos - i0).float()
    for b in range(B):
        on = torch.nonzero((A[b].amax((1, 2)) > floor) & (f[b] < SR / 2)).flatten()
        for s in range(0, len(on), 256):
            j = on[s:s + 256]
            a = A[b, j]                                                        # [m, nc, T]
            ph0 = [torch.rand(len(j), device=qt.device, generator=gen, dtype=torch.float64) * 2 * math.pi for _ in range(nc)]
            walk = [torch.cumsum(torch.randn(len(j), T, device=qt.device, generator=gen, dtype=torch.float64) * wander, 1) for _ in range(nc)]
            args = (a, f[b, j], torch.stack(ph0), torch.stack(walk), i0, wt, n)
            out[b] += torch.utils.checkpoint.checkpoint(_wet_chunk, *args, use_reentrant=False) if a.requires_grad else _wet_chunk(*args)
    return out


def _wet_chunk(a, fj, ph0, walk, i0, wt, n):
    """One chunk of wet oscillators: a [m, nc, T] -> [nc, n]; ph0 [nc, m], walk [nc, m, T] (random, fixed)."""
    ai = a[..., i0] * (1 - wt) + a[..., i0 + 1] * wt
    outs = []
    for c in range(a.shape[1]):
        wk = walk[c][:, i0] * (1 - wt.double()) + walk[c][:, i0 + 1] * wt.double()          # [m, n]
        arg = (2 * math.pi * fj.double()[:, None] * n / SR + ph0[c][:, None] + wk) % (2 * math.pi)
        outs.append((ai[:, c] * torch.cos(arg).float()).sum(0))
    return torch.stack(outs)


_NT = {}


def noise_tail(info, kc, n_samples, band_noise, reverb=1.0):
    """The hall tail of the noise (thud, action), as the engine's TailNoise: per bank bin X(t) = a X(t-1) + g P(t)
    on the noise power P = e^{3 mech} (KeyNetOsc's mech frames, with EQ), tail = a X(t-1), summed per room band,
    amplitude sqrt(c_band e^-16 band power) x reverb, linear ramps between frame centres, times independent band
    noise. info: KeyNetOsc parts (mech [B, T, nc, nb], room_a / room_g [B, nc, nb]); band_noise [B, nc, NB, n].
    Returns [B, nc, n] for the frames from kc on (the recursion runs over the whole clip, context included)."""
    dev = info["mech"].device
    if dev not in _NT:
        import os
        z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/tuning/noise_tail_norm.npz"))
        _NT[dev] = (torch.tensor(z["band_of_bin"], dtype=torch.long, device=dev), torch.tensor(z["c_band"], dtype=torch.float32, device=dev))
    bob, cb = _NT[dev]
    P = torch.exp(3.0 * info["mech"].float().clamp(max=8.0))                     # [B, T, nc, nb]
    tail = wet_power(P, info["room_a"], info["room_g"])[:, kc:]                    # [B, T', nc, nb]
    B, T, nc, nb = tail.shape
    NB = cb.shape[0]
    S = torch.zeros(B, T, nc, NB, device=dev).index_add(3, bob, tail)              # band sums
    A = reverb * torch.sqrt(cb * math.exp(-16.0) * S + 1e-20)                      # [B, T, nc, NB]
    prev = torch.cat([A[:, :1], A[:, :-1]], 1)
    ramp = (torch.arange(HOP, device=dev) + 1) / HOP
    Ai = prev[:, :, None] + ramp[None, None, :, None, None] * (A - prev)[:, :, None]   # [B, T, HOP, nc, NB]
    Ai = Ai.reshape(B, T * HOP, nc, NB).permute(0, 2, 3, 1)[..., :n_samples]
    return (Ai * band_noise[..., :Ai.shape[-1]]).sum(2)
