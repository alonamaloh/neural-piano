"""Measure how each year's piano in MAESTRO is tuned (stretch tuning).

For notes that sound with no interfering notes nearby (no other note within 2
semitones, and none an octave, 12th or two octaves below), find the peak of the
fundamental in a 0.5 s window starting 50 ms after the onset. Report the
median deviation from equal temperament at A4 = 440 Hz, in cents, per year
and pitch band.

    python3 tuning.py --data data/maestro16k --per-year 40
"""

import argparse
import csv
import os
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from midi_features import LOWEST_PITCH, load_performance

WIN = 0.5
DELAY = 0.05
PITCHES = range(36, 101)   # C2 .. E7
BANDS = [(36, 47, "C2-B2"), (48, 59, "C3-B3"), (60, 71, "C4-B4"),
         (72, 83, "C5-B5"), (84, 95, "C6-B6"), (96, 100, "C7-E7")]


def note_cents(args):
    root, rid, sr = args
    audio = np.load(os.path.join(root, "audio", rid + ".npy"), mmap_mode="r")
    perf = load_performance(os.path.join(root, "midi", rid + ".midi"))
    notes = [(LOWEST_PITCH + k, s, e) for k in range(88)
             for s, e in zip(np.asarray(perf.onsets[k]), np.asarray(perf.offsets[k]))]
    notes.sort(key=lambda x: x[1])
    starts = np.array([n[1] for n in notes])
    n_win = int(WIN * sr)
    nfft = 1 << 16
    w = np.hanning(n_win)
    out = []
    for p, s, e in notes:
        if p not in PITCHES or e - s < DELAY + WIN:
            continue
        t0, t1 = s + DELAY, s + DELAY + WIN
        # every note sounding at any time in [s - 1 s, t1]: keys or pedal may still ring
        j = np.searchsorted(starts, t1)
        bad = False
        for q, s2, e2 in notes[max(0, j - 200):j]:
            if (q, s2) == (p, s) or e2 < s - 1.0:
                continue
            d = p - q
            if abs(d) <= 2 or d in (12, 19, 24):
                bad = True
                break
        if bad:
            continue
        i0 = int(t0 * sr)
        x = np.asarray(audio[i0:i0 + n_win], np.float32)
        if len(x) < n_win:
            continue
        f_et = 440.0 * 2 ** ((p - 69) / 12)
        spec = np.abs(np.fft.rfft(x * w, nfft))
        lo, hi = (int(f_et * 2 ** (s_ / 12) * nfft / sr) for s_ in (-0.5, 0.5))
        k = lo + int(np.argmax(spec[lo:hi + 1]))
        if k <= lo or k >= hi:
            continue
        a, b, c = np.log(spec[k - 1:k + 2] + 1e-12)
        k_f = k + 0.5 * (a - c) / (a - 2 * b + c)          # parabolic peak
        if spec[k] < 10 * np.median(spec[lo:hi + 1]):       # need a clear peak
            continue
        out.append((p, 1200 * np.log2(k_f * sr / nfft / f_et)))
    return rid, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/maestro16k")
    ap.add_argument("--meta", default="data/midi_only/maestro-v3.0.0/maestro-v3.0.0.csv")
    ap.add_argument("--per-year", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    with open(os.path.join(args.data, "index.csv")) as f:
        index = list(csv.DictReader(f))
    with open(args.meta) as f:
        meta = list(csv.DictReader(f))
    assert len(index) == len(meta)
    for r, m in zip(index, meta):
        assert r["title"] == m["canonical_title"] and r["composer"] == m["canonical_composer"]
    by_year = defaultdict(list)
    for r, m in zip(index, meta):
        by_year[m["year"]].append(r["id"])
    rng = np.random.default_rng(0)
    jobs = []
    for y, ids in sorted(by_year.items()):
        for rid in rng.permutation(ids)[:args.per_year]:
            jobs.append((args.data, rid, int(index[0]["sr"])))
    year_of = {r["id"]: m["year"] for r, m in zip(index, meta)}

    cents = defaultdict(lambda: defaultdict(list))
    with Pool(args.workers) as pool:
        for rid, out in pool.imap_unordered(note_cents, jobs):
            for p, c in out:
                cents[year_of[rid]][p].append(c)

    print("median deviation from equal temperament (A4 = 440 Hz), cents; [number of notes]")
    print("year  " + "".join(f"{name:>14s}" for _, _, name in BANDS))
    for y in sorted(cents):
        row = []
        for lo, hi, _ in BANDS:
            v = [c for p in range(lo, hi + 1) for c in cents[y][p]]
            row.append(f"{np.median(v):+7.1f} [{len(v):4d}]" if len(v) >= 20 else f"{'-':>14s}")
        print(f"{y}  " + "".join(row))


if __name__ == "__main__":
    main()
