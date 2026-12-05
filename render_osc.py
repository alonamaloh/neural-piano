"""Step 4 of design/oscillator_vocoder.md: oscillator renderer for KeyNetOsc.

MIDI -> KeyNetOsc (partial powers per channel, partial frequencies for the
recording year) -> one steady oscillator per partial and channel:

    y_c(t) = sum_{k,h} A[k,h,c](t) cos(2 pi f[k,h] t + phi[k,h])
    A = 2 sqrt(q e^-16)        (q: KeyNetOsc's partial power, model units)

A is given every 2 ms and linearly interpolated per sample; phi is a fixed
random phase per partial. Only partials that ever exceed ~-110 dBFS are
rendered. No residual (noise, attacks): that is step 5's net. CPU by default.

    python3 render_osc.py runs/s1_osc_01/ckpt.pt           # the 4 validation clips -> samples/osc_render/<run>_<ckpt>/
"""
import argparse
import os
import sys

import numpy as np
import soundfile as sf
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import stage1
from stage1 import build_stage1, frame_features, SpecCorpus
from midi_features import clip_events, collate_events
from precompute_spec import dequantize

SR = 48000
CLIPS, START, SECONDS, BURN = [0, 20, 60, 100], 30, 3, 10


@torch.no_grad()
def model_parts(net, perf, year, k0, n, dev, chunk=2500):
    """KeyNetOsc frames k0 .. k0+n-1 (states carried): predicted frames, q [n, nc, 88, P], freqs [88, P]."""
    st = net.initial_state(1, dev)
    yi = torch.tensor([net.year_index(year)], device=dev)
    fr, qs, rs = [], [], []
    for s in range(k0, k0 + n, chunk):
        m = min(chunk, k0 + n - s)
        ev = collate_events([clip_events(perf, s / stage1.FRAME_SR, (s + m + 1) / stage1.FRAME_SR)])
        feats = frame_features({k: torch.from_numpy(v) for k, v in ev.items()}, m, dev)
        p, st, info = net(feats, st, yi, parts=True)
        fr.append(p[0].cpu()); qs.append(info["q"][0].cpu()); rs.append(info["resid"][0].cpu())
    model_parts.resid = torch.cat(rs)
    return torch.cat(fr), torch.cat(qs), info["freqs"][0].cpu()


def oscillators(q, freqs, n_samples, seed=0, floor_db=-110.0, dphase=None):
    """q [T, nc, 88, P] at 500 Hz -> audio [n_samples, nc]. dphase [88, P]: phase of the right channel
    relative to the left (data/tuning/stereo_phase.npz for the recording year)."""
    T, nc = q.shape[:2]
    A = 2 * torch.sqrt(q * np.exp(-16.0)).numpy()                  # amplitude per frame
    hop = SR // stage1.FRAME_SR
    tf = (np.arange(T) + 0.5) * hop                                 # frame centres, in samples
    n = np.arange(n_samples)
    f = freqs.numpy()
    rng = np.random.default_rng(seed)
    y = np.zeros((n_samples, nc))
    on = A.max(axis=(0, 1)) > 10 ** (floor_db / 20)                 # [88, P]
    for k, h in zip(*np.nonzero(on)):
        if f[k, h] >= SR / 2:
            continue
        ph = rng.uniform(0, 2 * np.pi)
        for c in range(nc):
            d = dphase[k, h] if (c == 1 and dphase is not None) else 0.0
            y[:, c] += np.interp(n, tf, A[:, c, k, h]) * np.cos(2 * np.pi * f[k, h] * n / SR + ph + d)
    return y, int(on.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    stage1.use_data(f"{ROOT}/data/maestro48s")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net = build_stage1(ck["config"], checkpoint=False).to(args.device).eval()
    net.load_state_dict(ck["ema"], strict=False)       # older KeyNetOsc checkpoints lack pan_year (starts at 0)
    name = os.path.basename(os.path.dirname(args.ckpt)) + f"_s{ck['step']}"
    out = args.out or f"{ROOT}/samples/osc_render/{name}"
    os.makedirs(out, exist_ok=True)
    val = SpecCorpus(f"{ROOT}/data/maestro48s", "validation")
    from data48 import Corpus48
    audio = Corpus48(f"{ROOT}/data/maestro48s", "validation")
    from analysis.osc_ceiling import sharp, BANDS
    fs = stage1.FRAME_SR
    H, Wd, err = [], [], []
    for ci in CLIPS:
        k0, n = (START - BURN) * fs, (BURN + SECONDS) * fs
        pred, q, freqs = model_parts(net, val.perf[ci], val.year[ci], k0, n, args.device)
        q, pred = q[BURN * fs:], pred[BURN * fs:]
        resid = model_parts.resid[BURN * fs:]
        share = 1 - torch.exp(3 * resid).sum() / torch.exp(3 * pred).sum()      # partials' share of the predicted power
        real_frames = torch.from_numpy(dequantize(np.asarray(val.spec[ci][START * fs:(START + SECONDS) * fs])))
        err.append((pred - real_frames).abs().mean().item() * stage1.DB_PER_UNIT)
        sp = np.load(f"{ROOT}/data/tuning/stereo_phase.npz")
        dphase = sp["phase"][[str(y) for y in sp["years"]].index(str(val.year[ci]))]
        y, n_on = oscillators(q, freqs, SECONDS * SR, seed=ci, dphase=dphase)
        y = np.clip(y, -1, 1)
        sf.write(f"{out}/osc_f{ci}.wav", y.astype(np.float32), SR)
        real = audio.clip(ci, START * SR, SECONDS * SR).T
        sf.write(f"{out}/real_f{ci}.wav", real, SR)
        h, w = sharp(y.mean(1), SR)
        hr, wr = sharp(real.mean(1), SR)
        H.append((h, hr)); Wd.append((w, wr))
        print(f"clip {ci}: {n_on} partials rendered, partials carry {100 * share:.0f}% of the predicted power, frame error {err[-1]:.2f} dB, "
              f"rms osc {20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-12):.1f} dBFS vs real "
              f"{20 * np.log10(np.sqrt((real ** 2).mean()) + 1e-12):.1f} dBFS", flush=True)
    hdr = "".join(f"{f'{lo / 1000:g}-{hi / 1000:g}k':>10s}" for lo, hi in BANDS)
    print(f"\n{name}: mean frame error {np.mean(err):.2f} dB (all of KeyNetOsc's output, vs real)")
    print("line height above floor (dB): oscillators / real\n        " + hdr)
    print("osc     " + "".join(f"{x:10.1f}" for x in np.nanmean([a for a, _ in H], 0)))
    print("real    " + "".join(f"{x:10.1f}" for x in np.nanmean([b for _, b in H], 0)))
    print("line width (Hz)\nosc     " + "".join(f"{x:10.1f}" for x in np.nanmean([a for a, _ in Wd], 0)))
    print("real    " + "".join(f"{x:10.1f}" for x in np.nanmean([b for _, b in Wd], 0)))


if __name__ == "__main__":
    main()
