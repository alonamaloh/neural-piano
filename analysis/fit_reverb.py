"""Item 3 of design/research_plan.md: the halls' reverb, measured after key releases.

Moments where the last held key is released with the sustain pedal up, and no key is pressed or
held for the next 0.9 s: the dampers stop the strings within ~0.1 s, so the sound that remains is
mostly the room. For each such moment and octave band (125 Hz - 8 kHz, L+R mixed): the band level
in 20 ms frames, a straight-line fit in dB from 0.12 s to 0.9 s after the release (frames above the
file's quiet floor + 6 dB only), giving a decay rate and RT60 = 60 dB / rate.

    python3 analysis/fit_reverb.py      # writes data/tuning/reverb_events.npz and prints per-year tables
"""
import os
import csv, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.signal import stft

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/analysis")
from midi_features import load_performance
from fit_tuning import year_table, D48, SR

BANDS = [(125, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]
T0, T1, QUIET = 0.12, 0.9, 0.9


def events(perf):
    """Release times after which nothing is held or pressed for QUIET s, sustain pedal up."""
    st, sv = perf.pedals[0]
    on_all = np.sort(np.concatenate([np.asarray(o) for o in perf.onsets]))
    iv = [(a, b) for k in range(88) for a, b in zip(perf.onsets[k], perf.offsets[k])]
    if not iv:
        return []
    offs = np.array([b for _, b in iv]); ons = np.array([a for a, _ in iv])
    out = []
    for t in np.unique(np.round(offs, 4)):
        if np.any((ons < t) & (offs > t + 1e-3)):            # another key still held
            continue
        if np.any((on_all > t - 0.3) & (on_all < t + QUIET)):  # a key pressed near it
            continue
        i0, i1 = np.searchsorted(st, t, "right") - 1, np.searchsorted(st, t + QUIET, "right")
        if np.max(sv[max(i0, 0):max(i1, i0 + 1)]) > 0.15:     # sustain pedal not up
            continue
        out.append(t)
    return out


def one(args):
    fid, year = args
    perf = load_performance(f"{D48}/midi/{fid}.midi")
    a = np.load(f"{D48}/audio/{fid}.npy", mmap_mode="r")
    res = []
    hop = 960
    for t in events(perf):
        i0, i1 = int((t - 0.1) * SR), int((t + T1 + 0.1) * SR)
        if i0 < 0 or i1 > len(a):
            continue
        x = np.asarray(a[i0:i1], np.float32).mean(1) / 32768
        f, tt, Z = stft(x, SR, nperseg=2048, noverlap=2048 - hop)
        P = np.abs(Z) ** 2
        tt = tt - 0.1
        row = []
        for lo, hi in BANDS:
            e = 10 * np.log10(P[(f >= lo) & (f < hi)].sum(0) + 1e-20)
            m = (tt >= T0) & (tt <= T1)
            floor = np.percentile(e, 5)
            use = m & (e > floor + 6)
            if use.sum() < 6:
                row.append(np.nan); continue
            slope = np.polyfit(tt[use], e[use], 1)[0]          # dB/s (negative)
            row.append(60.0 / -slope if slope < -1 else np.nan)
        res.append((int(year), int(fid), t, *row))
    return res


def main():
    years = year_table()
    with open(f"{D48}/index.csv") as f:
        ids = [r["id"] for r in csv.DictReader(f) if r["split"] == "train"]
    t0 = time.time()
    res = []
    with Pool(8) as p:
        for r in p.imap_unordered(one, [(x, years[x]) for x in ids], chunksize=2):
            res += r
    R = np.array(res)
    np.savez(f"{ROOT}/data/tuning/reverb_events.npz", R=R, bands=np.array(BANDS))
    print(f"{len(R)} release moments in {time.time() - t0:.0f} s")
    print("RT60 (s), median [25%-75%] per year and octave band; n = moments with a fit")
    print("year   n    " + "  ".join(f"{lo}-{hi:<5d}" for lo, hi in BANDS))
    for y in sorted(set(R[:, 0].astype(int))):
        m = R[:, 0] == y
        cells = []
        for j in range(len(BANDS)):
            v = R[m, 3 + j]; v = v[np.isfinite(v)]
            cells.append(f"{np.median(v):.2f}[{np.percentile(v,25):.2f}-{np.percentile(v,75):.2f}]" if len(v) >= 5 else "    -     ")
        print(f"{y}  {m.sum():4d}  " + " ".join(cells))


if __name__ == "__main__":
    main()
