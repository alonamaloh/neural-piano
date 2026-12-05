"""Milestone 1 of design/oscillator_vocoder.md: per-key tuning from MAESTRO.

For every reasonably isolated, sustained note in the training split (48 kHz,
L+R mixed): the spectrum of 0.6 s starting 50 ms after the onset; partial
peaks found step by step (first partials near the harmonic guess, then
further ones near the prediction of the fit so far); then a fit of

    f_h = h * f0 * sqrt(1 + B h^2)

per note (robust: partials more than 8 cents off are dropped and the fit is
redone). Notes with fewer than 6 good partials are dropped. Results per
(year, key): median f0 (cents from equal temperament, A4 = 440 Hz) and B,
their spread across notes, and counts.

    python3 analysis/fit_tuning.py            # writes data/tuning/notes.npz and tuning.npz
"""
import csv, os, sys, time
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from midi_features import load_performance

D48 = f"{ROOT}/data/maestro48s"
SR = 48000
SEG0, SEGLEN = 0.05, 0.6               # seconds after the onset
NFFT = 1 << 17                          # 0.37 Hz bins
FMAX = 20000.0
ET = 440 * 2 ** ((np.arange(88) - 48) / 12)
WIN = np.hanning(int(SEGLEN * SR))
FREQ = np.fft.rfftfreq(NFFT, 1 / SR)
DF = FREQ[1]
# starting guess for B per key: KeyNet2's learned B x 0.55 (its median ratio to the first fit)
import torch
B0 = 0.55 * torch.exp(torch.load(f"{ROOT}/runs/s1_key2_01/ckpt_60000.pt", map_location="cpu",
                                 weights_only=False)["ema"]["log_B"]).numpy().reshape(-1)[:88]
MIN_PARTIALS = np.where(np.arange(88) < 60, 6, 3)


def year_table():
    with open(f"{ROOT}/data/maestro16k/index.csv") as f:
        rows = list(csv.DictReader(f))
    with open(f"{ROOT}/data/midi_only/maestro-v3.0.0/maestro-v3.0.0.csv") as f:
        meta = list(csv.DictReader(f))
    return {a["id"]: b["year"] for a, b in zip(rows, meta)}


def candidates(perf):
    """(key, onset) of notes with velocity >= 0.25, held or pedalled through the
    segment, and no other onset from 50 ms before to the end of the segment."""
    on_all = np.sort(np.concatenate([np.asarray(o) for o in perf.onsets]))
    st, sv = perf.pedals[0]
    out = []
    end = SEG0 + SEGLEN
    for k in range(88):
        for t, off, v in zip(perf.onsets[k], perf.offsets[k], perf.velocities[k]):
            if v < 0.25:
                continue
            n_near = np.sum((on_all > t - 0.05) & (on_all < t + end))
            if n_near != 1:
                continue
            ped = sv[np.searchsorted(st, t + end, side="right") - 1] > 0.5
            if off < t + end and not ped:
                continue
            out.append((k, t))
    return out


def peak_near(dB, f, tol_hz):
    """Interpolated peak frequency within f +- tol_hz, if it stands 15 dB above the local floor."""
    lo, hi = int((f - tol_hz) / DF), int((f + tol_hz) / DF) + 1
    if lo < 2 or hi >= len(dB) - 2:
        return None
    i = lo + int(np.argmax(dB[lo:hi]))
    if i in (lo, hi - 1):
        return None
    w = int(20 / DF)
    floor = np.median(dB[max(0, i - w):i + w])
    if dB[i] - floor < 15:
        return None
    a, b, c = dB[i - 1], dB[i], dB[i + 1]
    p = 0.5 * (a - c) / (a - 2 * b + c)
    return (i + p) * DF, dB[i] - floor


def fit(h, f, w):
    """Weighted LS of log f = log h + log f0 + 0.5 log(1 + B h^2): grid over B, closed form for f0."""
    best = None
    for B in np.concatenate([[0.0], np.geomspace(1e-6, 0.1, 1500)]):
        r = np.log(f) - np.log(h) - 0.5 * np.log1p(B * h ** 2)
        lf0 = np.sum(w * r) / np.sum(w)
        e = np.sum(w * (r - lf0) ** 2)
        if best is None or e < best[0]:
            best = (e, np.exp(lf0), B)
    return best[1], best[2]


def analyse(seg, k):
    dB = 20 * np.log10(np.abs(np.fft.rfft(seg * WIN, NFFT)) + 1e-12)
    f0, B = ET[k], B0[k]
    hs, fs, ws = [], [], []
    hmax = 1
    for stage_h, tol_c in ((6, 40), (12, 15), (20, 10), (30, 8)):
        for h in range(hmax, stage_h + 1):
            fp = h * f0 * np.sqrt(1 + B * h * h)
            if fp > FMAX:
                break
            r = peak_near(dB, fp, max(1.5, fp * (2 ** (tol_c / 1200) - 1)))
            if r:
                hs.append(h); fs.append(r[0]); ws.append(min(r[1], 40.0))
        hmax = stage_h + 1
        if len(hs) >= max(2, MIN_PARTIALS[k] // 2):
            h_, f_, w_ = np.array(hs, float), np.array(fs), np.array(ws)
            f0, B = fit(h_, f_, w_)
    if len(hs) < MIN_PARTIALS[k]:
        return None
    h_, f_, w_ = np.array(hs, float), np.array(fs), np.array(ws)
    for _ in range(2):    # drop partials more than 8 cents off, refit
        pred = h_ * f0 * np.sqrt(1 + B * h_ ** 2)
        ok = np.abs(1200 * np.log2(f_ / pred)) < 8
        if ok.sum() < MIN_PARTIALS[k]:
            return None
        h_, f_, w_ = h_[ok], f_[ok], w_[ok]
        f0, B = fit(h_, f_, w_)
    pred = h_ * f0 * np.sqrt(1 + B * h_ ** 2)
    rms_c = np.sqrt(np.mean((1200 * np.log2(f_ / pred)) ** 2))
    return 1200 * np.log2(f0 / ET[k]), B, len(h_), rms_c


def one(args):
    fid, year = args
    perf = load_performance(f"{D48}/midi/{fid}.midi")
    a = np.load(f"{D48}/audio/{fid}.npy", mmap_mode="r")
    out = []
    n = int(SEGLEN * SR)
    for k, t in candidates(perf):
        i = int((t + SEG0) * SR)
        if i + n > len(a):
            continue
        seg = np.asarray(a[i:i + n], np.float32).mean(1) / 32768
        r = analyse(seg, k)
        if r:
            out.append((int(year), k, *r))
    return out


def main():
    years = year_table()
    with open(f"{D48}/index.csv") as f:
        ids = [r["id"] for r in csv.DictReader(f) if r["split"] == "train"]
    t0 = time.time()
    res = []
    with Pool(16) as p:
        for i, r in enumerate(p.imap_unordered(one, [(x, years[x]) for x in ids], chunksize=2)):
            res += r
            if i % 100 == 0:
                print(f"{i}/{len(ids)} files, {len(res)} notes, {time.time() - t0:.0f} s", flush=True)
    R = np.array(res)                     # year, key, cents, B, n_partials, rms cents
    os.makedirs(f"{ROOT}/data/tuning", exist_ok=True)
    np.savez(f"{ROOT}/data/tuning/notes.npz", notes=R)
    yrs = sorted(set(R[:, 0].astype(int)))
    cents = np.full((len(yrs), 88), np.nan); B = np.full((len(yrs), 88), np.nan)
    cents_mad = np.full((len(yrs), 88), np.nan); count = np.zeros((len(yrs), 88), int)
    for yi, y in enumerate(yrs):
        for k in range(88):
            m = (R[:, 0] == y) & (R[:, 1] == k)
            count[yi, k] = m.sum()
            if m.sum() >= 3:
                cents[yi, k] = np.median(R[m, 2])
                cents_mad[yi, k] = np.median(np.abs(R[m, 2] - cents[yi, k]))
                B[yi, k] = np.exp(np.median(np.log(np.maximum(R[m, 3], 1e-7))))
    np.savez(f"{ROOT}/data/tuning/tuning.npz", years=np.array(yrs), cents=cents, B=B,
             cents_mad=cents_mad, count=count)
    print(f"\n{len(R)} notes fitted from {len(ids)} files in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
