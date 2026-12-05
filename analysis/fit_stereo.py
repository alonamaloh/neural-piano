"""Left/right phase of every partial, per key and year (for the oscillator renderer).

For the isolated, sustained notes of analysis/fit_tuning.py (training split):
spectra of L and R over 0.6 s from 50 ms after the onset; at each partial
(predicted by the step-1 tables, refined to the local peak, >= 15 dB above
the local floor) the phase difference dphi = arg(R conj(L)) and the level
difference. Then, per (year, key, partial): circular mean of dphi and its
consistency R = |mean exp(i dphi)| (1: the same in every note; about
1/sqrt(n): random), and the same per file, to see if the setup changes from
day to day within a year. Also per (year, key): the time delay tau that
best explains dphi = 2 pi f tau + c.

    python3 analysis/fit_stereo.py      # writes data/tuning/stereo_notes.npz
"""
import os
import csv, sys, time
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/analysis")
from midi_features import load_performance
from fit_tuning import candidates, year_table, D48, SR, SEG0, SEGLEN, NFFT, WIN, DF

T = dict(np.load(f"{ROOT}/data/tuning/tuning_smooth.npz"))     # loaded eagerly: workers share it
YEARS = [int(y) for y in T["years"]]
ET = 440 * 2 ** ((np.arange(88) - 48) / 12)
P_MAX = 32


def one(args):
    fid, year = args
    perf = load_performance(f"{D48}/midi/{fid}.midi")
    a = np.load(f"{D48}/audio/{fid}.npy", mmap_mode="r")
    yi = YEARS.index(int(year))
    out = []
    n = int(SEGLEN * SR)
    for k, t in candidates(perf):
        i = int((t + SEG0) * SR)
        if i + n > len(a):
            continue
        seg = np.asarray(a[i:i + n], np.float32) / 32768
        XL = np.fft.rfft(seg[:, 0] * WIN, NFFT); XR = np.fft.rfft(seg[:, 1] * WIN, NFFT)
        dB = 10 * np.log10(np.abs(XL) ** 2 + np.abs(XR) ** 2 + 1e-20)
        f0 = ET[k] * 2 ** (T["cents_year"][yi, k] / 1200)
        for h in range(1, P_MAX + 1):
            f = h * f0 * np.sqrt(1 + T["B"][k] * h * h)
            if f > 20000:
                break
            tol = max(1.5, f * (2 ** (15 / 1200) - 1))
            lo, hi = int((f - tol) / DF), int((f + tol) / DF) + 1
            j = lo + int(np.argmax(dB[lo:hi]))
            w = int(20 / DF)
            if dB[j] - np.median(dB[max(0, j - w):j + w]) < 15:
                continue
            c = XR[j] * np.conj(XL[j])
            out.append((int(year), int(fid), k, h, j * DF, np.angle(c),
                        10 * np.log10(np.abs(XR[j]) ** 2 / (np.abs(XL[j]) ** 2 + 1e-30)), dB[j]))
    return out


def main():
    years = year_table()
    with open(f"{D48}/index.csv") as f:
        ids = [r["id"] for r in csv.DictReader(f) if r["split"] == "train"]
    t0 = time.time()
    res = []
    with Pool(16) as p:
        for r in p.imap_unordered(one, [(x, years[x]) for x in ids], chunksize=2):
            res += r
    R = np.array(res)      # year, file, key, h, freq, dphi, level diff R-L (dB), level
    np.savez(f"{ROOT}/data/tuning/stereo_notes.npz", R=R)
    print(f"{len(R)} partial measurements in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
