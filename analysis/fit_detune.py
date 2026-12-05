"""Step 2a of design/oscillator_vocoder.md: detune between the strings of a note.

A key's 2-3 strings are tuned a little apart, so each partial is 2-3 close
tones that beat. For long, cleanly started notes (held or pedalled >= 1.6 s,
no other onset in the first 1.0 s), each of the first partials (below 4 kHz)
is shifted to 0 Hz at its predicted frequency (step-1 tables), low-passed to
+-6 Hz, sampled at 50 Hz over 0.1-1.6 s, and fitted with 2 damped tones
(matrix pencil). The gap between the two tones, in cents, is the detune.
Kept only if both tones are within 10 dB of each other and the gap is
between 0.05 and 4 Hz. Results per key: median gap over notes and partials.

    python3 analysis/fit_detune.py      # writes data/tuning/detune.npz
"""
import os
import csv, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.signal import firwin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/analysis")
from midi_features import load_performance
from fit_tuning import year_table, D48, SR

T = np.load(f"{ROOT}/data/tuning/tuning_smooth.npz")
YEARS, CENTS_Y, BT = [int(y) for y in T["years"]], T["cents_year"], T["B"]
ET = 440 * 2 ** ((np.arange(88) - 48) / 12)
T0, T1, DEC = 0.1, 1.6, 960          # analysis window (s after onset), decimation to 50 Hz
LP = firwin(4 * DEC + 1, 6.0, fs=SR)


def partial_freq(k, h, year):
    f0 = ET[k] * 2 ** (CENTS_Y[YEARS.index(int(year)), k] / 1200)
    return h * f0 * np.sqrt(1 + BT[k] * h * h)


def candidates(perf):
    on_all = np.sort(np.concatenate([np.asarray(o) for o in perf.onsets]))
    st, sv = perf.pedals[0]
    out = []
    for k in range(10, 88):                    # keys with 2-3 strings
        for t, off, v in zip(perf.onsets[k], perf.offsets[k], perf.velocities[k]):
            if v < 0.3:
                continue
            if np.sum((on_all > t - 0.05) & (on_all < t + 1.0)) != 1:
                continue
            ped = sv[np.searchsorted(st, t + T1, side="right") - 1] > 0.5
            if off < t + T1 and not ped:
                continue
            out.append((k, t))
    return out


def pencil(z, p=2):
    """Matrix pencil: p damped complex exponentials in z (uniformly sampled)."""
    n = len(z); L = n // 2
    Y = np.array([z[i:i + L + 1] for i in range(n - L)])
    U, s, Vh = np.linalg.svd(Y, full_matrices=False)
    V = Vh[:p].conj().T
    V1, V2 = V[:-1], V[1:]
    poles = np.linalg.eigvals(np.linalg.pinv(V1) @ V2)
    Z = np.vander(poles, n, increasing=True).T
    amp = np.linalg.lstsq(Z, z, rcond=None)[0]
    return poles, amp


def one(args):
    fid, year = args
    perf = load_performance(f"{D48}/midi/{fid}.midi")
    a = np.load(f"{D48}/audio/{fid}.npy", mmap_mode="r")
    out = []
    for k, t in candidates(perf):
        i0, i1 = int((t + T0) * SR) - 2 * DEC, int((t + T1) * SR) + 2 * DEC
        if i1 > len(a):
            continue
        x = np.asarray(a[i0:i1], np.float32).mean(1) / 32768
        n = np.arange(len(x))
        for h in range(1, 7):
            f = partial_freq(k, h, year)
            if f > 4000:
                break
            bb = np.convolve(x * np.exp(-2j * np.pi * f * n / SR), LP, mode="valid")[::DEC]
            if len(bb) < 20 or np.abs(bb).max() < 1e-5:
                continue
            poles, amp = pencil(bb, 2)
            fr = np.angle(poles) * (SR / DEC) / (2 * np.pi)          # Hz offsets
            A = np.abs(amp)
            if A.min() < A.max() * 10 ** (-10 / 20):
                continue
            gap = abs(fr[0] - fr[1])
            if 0.05 < gap < 4.0 and np.all(np.abs(poles) < 1.05):
                out.append((k, h, 1731.2 * np.log(1 + gap / f)))       # cents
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
    R = np.array(res)
    med = np.full(88, np.nan); cnt = np.zeros(88, int)
    for k in range(88):
        m = R[:, 0] == k
        cnt[k] = m.sum()
        if m.sum() >= 5:
            med[k] = np.median(R[m, 2])
    np.savez(f"{ROOT}/data/tuning/detune.npz", gaps=R, median_cents=med, count=cnt)
    print(f"{len(R)} partial measurements in {time.time() - t0:.0f} s")
    for lo, hi, nm in [(10, 30, "keys 10-29 (2 strings)"), (30, 50, "keys 30-49"), (50, 70, "keys 50-69"), (70, 88, "keys 70-87")]:
        m = (R[:, 0] >= lo) & (R[:, 0] < hi)
        if m.sum():
            q = np.percentile(R[m, 2], [25, 50, 75])
            print(f"  {nm:24s} n={m.sum():5d}  gap cents: 25% {q[0]:.2f}  median {q[1]:.2f}  75% {q[2]:.2f}")
    for h in range(1, 7):
        m = R[:, 1] == h
        if m.sum():
            print(f"  partial {h}: n={m.sum():5d}  median gap {np.median(R[m, 2]):.2f} cents")


if __name__ == "__main__":
    main()
