"""Build a small fake dataset in the same format as preprocess.py, by rendering
real MAESTRO MIDI with a crude additive synth. Used to test the pipeline.

    python3 make_toy_dataset.py data/midi_only/maestro-v3.0.0 data/toy16k
"""

import argparse
import csv
import glob
import os
import random
import shutil

import numpy as np

from midi_features import LOWEST_PITCH, load_performance


def render(perf, seconds, sr):
    n = int(seconds * sr)
    out = np.zeros(n, np.float64)
    sus_t, sus_v = perf.pedals[0]
    for k in range(88):
        f0 = 440.0 * 2 ** ((k + LOWEST_PITCH - 69) / 12)
        for on, off, vel in zip(perf.onsets[k], perf.offsets[k], perf.velocities[k]):
            if on >= seconds:
                break
            # The damper falls at key-up, or later if the sustain pedal is down.
            j = np.searchsorted(sus_t, off, side="right") - 1
            rel = off
            while j < len(sus_t) and sus_v[j] >= 0.5:
                j += 1
                rel = sus_t[j] if j < len(sus_t) else seconds
            i0 = int(np.ceil(on * sr))
            i1 = min(n, int((rel + 0.5) * sr), i0 + 10 * sr)
            t = np.arange(i0, i1) / sr - on
            tau = 3.0 * (261.6 / f0) ** 0.5
            env = np.exp(-t / tau) * np.where(t < rel - on, 1.0,
                                             np.exp(-np.maximum(t - (rel - on), 0) / 0.08))
            env *= 1 - np.exp(-t / 0.002)               # 2 ms attack
            tone = np.zeros_like(t)
            for p in range(1, 7):
                fp = f0 * p * np.sqrt(1 + 1e-4 * p * p)
                if fp < 0.45 * sr:
                    tone += np.sin(2 * np.pi * fp * t) / p * vel ** (1.0 / p)
            out[i0:i1] += vel ** 2 * env * tone
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("midi_root")
    ap.add_argument("out")
    ap.add_argument("--files", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--sr", type=int, default=16000)
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "audio"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "midi"), exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.midi_root, "*", "*.midi")))
    random.Random(0).shuffle(files)
    rows = []
    for i, path in enumerate(files[:args.files]):
        audio = render(load_performance(path), args.seconds, args.sr)
        audio *= 0.5 / max(1e-9, np.abs(audio).max())
        np.save(os.path.join(args.out, "audio", f"{i:04d}.npy"),
                np.round(audio * 32768).astype(np.int16))
        shutil.copy(path, os.path.join(args.out, "midi", f"{i:04d}.midi"))
        split = "validation" if i < args.files // 5 else "train"
        rows.append([f"{i:04d}", split, len(audio), args.sr, "toy", os.path.basename(path), 0.5])
        print(f"{i + 1}/{args.files}", flush=True)
    with open(os.path.join(args.out, "index.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "n_samples", "sr", "composer", "title", "peak"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
