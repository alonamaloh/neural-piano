"""Convert MAESTRO v3 into int16 arrays (16 kHz mono by default), reading straight from the zip.

    python3 preprocess.py data/maestro-v3.0.0.zip data/maestro16k
    python3 preprocess.py data/maestro-v3.0.0.zip data/maestro48s --sr 48000 --stereo

Output:
    <out>/audio/<id>.npy   int16 audio at --sr: [n] mono, or [n, 2] (L, R) with --stereo
    <out>/midi/<id>.midi   the matching MIDI file
    <out>/index.csv        id, split, n_samples, sr, composer, title, peak
"""

import argparse
import csv
import io
import os
import zipfile
from math import gcd
from multiprocessing import Pool

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = "maestro-v3.0.0/"


def convert(job):
    zip_path, out, sr, stereo, i, row = job
    audio_out = os.path.join(out, "audio", f"{i:04d}.npy")
    midi_out = os.path.join(out, "midi", f"{i:04d}.midi")
    with zipfile.ZipFile(zip_path) as zf:
        if not os.path.exists(midi_out):
            with open(midi_out, "wb") as f:
                f.write(zf.read(ROOT + row["midi_filename"]))
        if os.path.exists(audio_out):
            x = np.load(audio_out, mmap_mode="r")
            return i, len(x), float(np.abs(x).max()) / 32768
        data, in_sr = sf.read(io.BytesIO(zf.read(ROOT + row["audio_filename"])),
                              dtype="float32", always_2d=True)
    x = data[:, :2] if stereo else data.mean(axis=1)
    g = gcd(sr, in_sr)
    y = x if sr == in_sr else resample_poly(x, sr // g, in_sr // g, axis=0)
    peak = float(np.abs(y).max())
    y = np.clip(np.round(y * 32768), -32768, 32767).astype(np.int16)
    np.save(audio_out + ".tmp.npy", y)
    os.replace(audio_out + ".tmp.npy", audio_out)
    return i, len(y), peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("out")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--stereo", action="store_true", help="keep L and R instead of mixing to mono")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "audio"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "midi"), exist_ok=True)
    with zipfile.ZipFile(args.zip) as zf:
        rows = list(csv.DictReader(io.TextIOWrapper(zf.open(ROOT + "maestro-v3.0.0.csv"),
                                                    encoding="utf-8")))
    jobs = [(args.zip, args.out, args.sr, args.stereo, i, row) for i, row in enumerate(rows)]
    results = {}
    with Pool(args.workers) as pool:
        for n_done, (i, n, peak) in enumerate(pool.imap_unordered(convert, jobs), 1):
            results[i] = (n, peak)
            if n_done % 20 == 0 or n_done == len(jobs):
                print(f"{n_done}/{len(jobs)} files", flush=True)

    with open(os.path.join(args.out, "index.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "n_samples", "sr", "composer", "title", "peak"])
        for i, row in enumerate(rows):
            n, peak = results[i]
            w.writerow([f"{i:04d}", row["split"], n, args.sr, row["canonical_composer"],
                        row["canonical_title"], f"{peak:.4f}"])
    clipped = sum(1 for n, p in results.values() if p > 1.0)
    print(f"done; {clipped} files had peaks above full scale after resampling")


if __name__ == "__main__":
    main()
