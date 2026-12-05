"""Compute the log filter-bank spectrogram of every recording once, for stage 1.

    python3 precompute_spec.py --data data/maestro16k
    python3 precompute_spec.py --data data/maestro48s --bank48     (48 kHz, 2 ms, stereo)

Writes <data>/spec/<id>.npy: uint8 [n_samples // hop, n_bins] (mono) or
[n_samples // hop, 2, n_bins] (stereo audio [n, 2]), the same
normalized frames the vocoder sees (filter bank warmed up on the PRE_ROLL
samples before each point, zeros before the file starts), quantized:

    x = q * Q_STEP + Q_MIN        (normalized log power; step 0.03 = 0.4 dB)
"""

import argparse
import os
import time

import numpy as np
import torch

from data import read_index
from logbank import BANK48, NORM_MEAN, NORM_STD, LogBank

Q_MIN, Q_STEP = -1.8, 0.03


def quantize(x):
    return np.clip(np.round((x - Q_MIN) / Q_STEP), 0, 255).astype(np.uint8)


def dequantize(q):
    return q.astype(np.float32) * Q_STEP + Q_MIN


def file_frames(bank, audio, seconds=10):
    """audio int16 [n] or [n, C] -> normalized frames float32 [n // hop, n_bins] or [n // hop, C, n_bins]."""
    H, pre, seg = bank.hop, bank.pre_roll, seconds * bank.sr // bank.hop * bank.hop
    mono = audio.ndim == 1
    a = audio[:, None] if mono else audio
    n = len(a) // H * H
    x = np.concatenate([np.zeros((pre, a.shape[1]), np.float32), a[:n].astype(np.float32) / 32768]).T   # [C, pre + n]
    out = []
    for s in range(0, n, seg):
        e = min(s + seg, n)
        chunk = torch.from_numpy(np.ascontiguousarray(x[:, s:e + pre])).to(bank.a.device)     # channels as the batch
        f = bank.frames(chunk)[:, pre // H:]                                          # [C, F, n_bins]
        out.append(((f - NORM_MEAN) / NORM_STD).transpose(0, 1).cpu().numpy())
    f = np.concatenate(out)
    return f[:, 0] if mono else f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/maestro16k")
    ap.add_argument("--bank48", action="store_true", help="48 kHz bank: 228 bins, 2 ms frames")
    ap.add_argument("--seconds", type=int, default=10, help="audio per GPU pass (memory)")
    ap.add_argument("--device", default="cuda", help="cuda or cpu (cpu: slower, leaves the GPU alone)")
    args = ap.parse_args()
    out_dir = os.path.join(args.data, "spec")
    os.makedirs(out_dir, exist_ok=True)
    bank = (LogBank(**BANK48) if args.bank48 else LogBank(16000)).to(args.device)
    rows = [r for s in ("validation", "test", "train") for r in read_index(args.data, s)]
    t0 = time.time()
    for i, r in enumerate(rows):
        path = os.path.join(out_dir, r["id"] + ".npy")
        if os.path.exists(path):
            continue
        a = np.load(os.path.join(args.data, "audio", r["id"] + ".npy"))
        q = quantize(file_frames(bank, a, args.seconds))
        np.save(path + ".tmp.npy", q)
        os.replace(path + ".tmp.npy", path)
        if i % 50 == 0:
            print(f"{i}/{len(rows)} files, {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
