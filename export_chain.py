"""Export stage 1 (SpecNet) and the vocoder for the C++ chain engine (cpp/chain.cpp).

    python3 export_chain.py --stage1 runs/s1_01/ckpt.pt --vocoder runs/gan05/ckpt.pt \
        --out-dir cpp/models [--midi song.midi] [--check]

Writes (little-endian; int32 header fields, float32 arrays, each array
preceded by its int32 length):
  spec.bin     SPN1  stage-1 weights (averaged weights)
  voc.bin      VOC1  vocoder weights (averaged weights)
  events.bin   EVT1  a MIDI performance as a sorted event list (with --midi)
  check.bin    CHK2  PyTorch reference numbers (with --check):
                     MIDI features + stage-1 frames for some events, and
                     frames + noise -> vocoder audio, all in float32.
Output rows of the last layers are zero-padded to a multiple of 64.
"""

import argparse
import math
import os
import struct

import numpy as np
import torch

from export_cpp import write_tensor
from midi_features import N_FEATURES, PEDAL_CCS, load_performance

EVT_ON, EVT_OFF, EVT_PEDAL = 0, 1, 2


def write_block(f, sd, p):
    theta = sd[p + "theta_base"] * torch.exp(sd[p + "log_pitch"])        # float32, as PyTorch
    for name in ["norm1.weight", "in_proj.weight", "in_proj.bias", "out_proj.weight", "out_proj.bias",
                 "norm2.weight", "mlp_in.weight", "mlp_in.bias", "mlp_out.weight", "mlp_out.bias"]:
        write_tensor(f, sd[p + name])
    write_tensor(f, torch.cos(theta.double())); write_tensor(f, torch.sin(theta.double()))


def pad_rows(w, b, mult=64):
    n = -(-w.shape[0] // mult) * mult
    wp = torch.zeros(n, w.shape[1]); wp[:w.shape[0]] = w
    bp = torch.zeros(n); bp[:b.shape[0]] = b
    return wp, bp


def export_spec(ck, path, year=None):
    """year: recording year to imitate (e.g. "2011"); its learned vector is folded
    into the stem bias. None: no year vector (the model's 'average' recording)."""
    sd, cfg = {k: v.float().cpu() for k, v in ck["ema"].items()}, ck["config"]
    if "year_emb.weight" in sd:
        sd["stem.bias"] = sd["stem.bias"].clone()
        if year is not None:
            sd["stem.bias"] += sd["year_emb.weight"][cfg["years"].index(str(year))]
    n_out = sd["out.weight"].shape[0]
    w, b = pad_rows(sd["out.weight"], sd["out.bias"])
    with open(path, "wb") as f:
        f.write(b"SPN1")
        f.write(struct.pack("<7i", cfg["C"], cfg["N"], cfg["H"], cfg["n_blocks"], N_FEATURES, n_out, w.shape[0]))
        write_tensor(f, sd["stem.weight"]); write_tensor(f, sd["stem.bias"])
        for i in range(cfg["n_blocks"]):
            write_block(f, sd, f"blocks.{i}.")
        write_tensor(f, sd["norm.weight"]); write_tensor(f, w); write_tensor(f, b)


def export_key(ck, path, year=None, min_floor=False):
    """KeyNet -> KEY1. min_floor: lower the learned noise floor of every bin to the
    quietest value the filter bank can produce (never below it: the vocoder has
    not seen such inputs; never raised). The key vector and the year vector enter the stem
    linearly, so they are folded into one stem bias per key."""
    from keynet import KEY_IN, N_KNOCK, N_REL, REL_LO
    sd, cfg = {k: v.float().cpu() for k, v in ck["ema"].items()}, ck["config"]
    C, emb = cfg["C"], sd["key_emb.weight"].shape[1]
    W, b = sd["stem.weight"], sd["stem.bias"]                       # [C, 8 + 2 emb]
    yv = torch.zeros(emb)
    eq = torch.zeros(sd["floor"].shape[0])
    if year is not None and cfg.get("years"):
        yi = cfg["years"].index(str(year))
        yv, eq = sd["year_in.weight"][yi], sd["eq.weight"][yi]
    floor = sd["floor"]
    if min_floor:                        # the frame's floor is floor + eq
        from logbank import LOG_FLOOR, NORM_MEAN, NORM_STD
        floor = torch.minimum(floor, (math.log(LOG_FLOOR) - NORM_MEAN) / NORM_STD - eq)
    bias = (torch.cat([sd["key_emb.weight"], yv.expand(88, emb)], 1) @ W[:, KEY_IN:].T) + b   # [88, C]
    w_out, b_out = pad_rows(sd["out.weight"], sd["out.bias"], mult=16)
    n_bins = sd["floor"].shape[0]
    with open(path, "wb") as f:
        f.write(b"KEY1")
        f.write(struct.pack("<9i", C, cfg["N"], cfg["H"], cfg["n_blocks"], N_REL, REL_LO, N_KNOCK, n_bins, w_out.shape[0]))
        write_tensor(f, W[:, :KEY_IN].contiguous()); write_tensor(f, torch.zeros(C))
        write_tensor(f, bias)
        for i in range(cfg["n_blocks"]):
            write_block(f, sd, f"blocks.{i}.")
        write_tensor(f, sd["norm.weight"]); write_tensor(f, w_out); write_tensor(f, b_out)
        write_tensor(f, torch.exp(3.0 * sd["knock"])); write_tensor(f, torch.exp(3.0 * floor)); write_tensor(f, eq)


def export_stage1(ck, path, year=None, min_floor=False):
    if ck["config"].get("arch") == "keynet":
        export_key(ck, path, year, min_floor)
    else:
        assert not min_floor, "only KeyNet has a separate noise floor"
        export_spec(ck, path, year)


def export_voc(ck, path):
    sd, c = {k: v.float().cpu() for k, v in ck["ema"].items()}, ck["config"]
    n_cond = sd["frame_stem.weight"].shape[1]
    n_noise = sd["noise_in.weight"].shape[1]
    w, b = pad_rows(sd["out.weight"], sd["out.bias"])
    with open(path, "wb") as f:
        f.write(b"VOC1")
        f.write(struct.pack("<11i", c["Cf"], c["Nf"], c["Hf"], c["nf"], c["Cs"], c["Ns"], c["Hs"], c["ns"],
                            n_noise, 80, n_cond))
        write_tensor(f, sd["frame_stem.weight"]); write_tensor(f, sd["frame_stem.bias"])
        for i in range(c["nf"]):
            write_block(f, sd, f"frame_blocks.{i}.")
        write_tensor(f, sd["frame_norm.weight"])
        write_tensor(f, sd["up.weight"]); write_tensor(f, sd["up.bias"])
        write_tensor(f, sd["noise_in.weight"]); write_tensor(f, sd["noise_in.bias"])
        for i in range(c["ns"]):
            write_block(f, sd, f"sample_blocks.{i}.")
        write_tensor(f, sd["out_norm.weight"]); write_tensor(f, w); write_tensor(f, b)


def perf_events(perf):
    """Performance -> sorted (time, kind, index, value). At equal times: off, pedal, on."""
    ev = []
    for k in range(88):
        for on, off, vel in zip(perf.onsets[k], perf.offsets[k], perf.velocities[k]):
            ev.append((on, 2, EVT_ON, k, float(vel)))
            ev.append((off, 0, EVT_OFF, k, 0.0))
    for p, (times, values) in enumerate(perf.pedals):
        for t, v in zip(times[1:], values[1:]):            # first entry is the initial 0
            ev.append((t, 1, EVT_PEDAL, p, float(v)))
    ev.sort(key=lambda e: (e[0], e[1]))
    return [(t, kind, idx, v) for t, _, kind, idx, v in ev]


def write_events(events, path):
    with open(path, "wb") as f:
        f.write(b"EVT1")
        f.write(struct.pack("<i", len(events)))
        for t, kind, idx, v in events:
            f.write(struct.pack("<dii f", t, kind, idx, v))


@torch.no_grad()
def write_check(spec_ck, voc_ck, perf, path, n_frames=400, start_s=30.0, dev="cuda", year=None):
    """References computed in float32 (no autocast)."""
    from stage1 import build_stage1, FRAME_SR, frame_features
    from midi_features import clip_events, collate_events
    from gan import Vocoder
    net = build_stage1(spec_ck["config"], checkpoint=False).eval(); net.load_state_dict(spec_ck["ema"])
    G = Vocoder(**voc_ck["config"], checkpoint=False).eval(); G.load_state_dict(voc_ck["ema"])
    net, G = net.to(dev), G.to(dev)
    # stage 1 from time 0 to start + n_frames (the C++ side runs the same events from 0)
    k1 = int(start_s * FRAME_SR) + n_frames
    ev = collate_events([clip_events(perf, 0.0, (k1 + 1) / FRAME_SR)])
    feats = frame_features({k: torch.from_numpy(v) for k, v in ev.items()}, k1, dev)
    yi = torch.tensor([net.year_index(year)], device=dev) if (year is not None and net.years) else None
    frames, _ = net(feats, None, yi)
    feats, frames = feats[0, -n_frames:], frames[0, -n_frames:]
    # vocoder on those frames (from zero state), fixed noise
    noise = torch.randn(1, n_frames * 80, G.n_noise, generator=torch.Generator().manual_seed(0)).to(dev)
    y, _ = G(frames[None], noise)
    with open(path, "wb") as f:
        f.write(b"CHK2")
        f.write(struct.pack("<ii", n_frames, k1 - n_frames))
        for t in (feats, frames, noise[0], y[0]):
            write_tensor(f, t.float())
    print(f"check: {n_frames} frames from frame {k1 - n_frames}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--vocoder", required=True)
    ap.add_argument("--out-dir", default="cpp/models")
    ap.add_argument("--midi", help="MIDI file to write as events.bin")
    ap.add_argument("--check", action="store_true", help="write check.bin (needs --midi)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--year", help="recording year to imitate (stage 1 with year vectors)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    spec_ck = torch.load(args.stage1, map_location="cpu", weights_only=False)
    voc_ck = torch.load(args.vocoder, map_location="cpu", weights_only=False)
    export_stage1(spec_ck, os.path.join(args.out_dir, "spec.bin"), year=args.year)
    export_voc(voc_ck, os.path.join(args.out_dir, "voc.bin"))
    if args.midi:
        perf = load_performance(args.midi)
        write_events(perf_events(perf), os.path.join(args.out_dir, "events.bin"))
        if args.check:
            write_check(spec_ck, voc_ck, perf, os.path.join(args.out_dir, "check.bin"), dev=args.device, year=args.year)
    print("exported to", args.out_dir)


if __name__ == "__main__":
    main()
