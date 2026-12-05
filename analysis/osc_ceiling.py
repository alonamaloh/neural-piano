"""Ceiling test for an oscillator ("harmonic plus noise") vocoder.

For the 4 listening clips (validation files 0, 20, 60, 100; 30-33 s):
  1. keys that may sound: a MIDI onset in the 8 s before the clip or in it
  2. per key, tune f0 (+-40 cents) and the stretch B (KeyNet2's value x 1/4..4)
     to the peaks of a 4 s long-window spectrum
  3. one oscillator per partial below 20 kHz (at most 256 per key), at
     h f0 sqrt(1 + B h^2)
  4. each partial's power per 5.3 ms frame from an 85 ms STFT, by
     non-negative fitting of all partials at once (KL divergence), so partials
     of different keys that overlap share the energy; zero before the key's
     first onset in the clip
  5. resynthesis: steady oscillators (free-running phase, random start) with
     the fitted amplitude, linearly interpolated: no phase from the recording
Then line height above floor and line width per octave (as in the earlier
check), and how much of the real energy per octave the oscillators carry.
WAVs (mono, 48 kHz) go to samples/osc_ceiling/.

CPU only.
"""
import os, sys, time
import numpy as np
import soundfile as sf
import torch
from scipy.signal import stft, find_peaks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data48 import Corpus48
from midi_features import load_performance

torch.set_num_threads(12)
SR, START, SEC, PRE = 48000, 30.0, 3.0, 1.0
NW, HOP = 4096, 256
CLIPS = [0, 20, 60, 100]
PRUNE = float(os.environ.get("PRUNE", 0))     # dB above the local floor a partial must reach (0: keep all)
SMOOTH = int(os.environ.get("SMOOTH", 1))     # frames of envelope smoothing (1: none)
TUNING = os.environ.get("TUNING", "clip")       # clip: grid search on the clip itself; tables: step-1 tables (per year)
STRINGS = os.environ.get("STRINGS", "1")        # 1: one oscillator per partial; piano: 1/2/3 detuned strings by key
CAP = int(os.environ.get("CAP", 256))           # partials per key


def detune_table():
    """Spread (cents) between a key's strings, from data/tuning/detune.npz (partials 3+), smoothed over keys."""
    g = np.load(f"{ROOT}/data/tuning/detune.npz")["gaps"]
    g = g[g[:, 1] >= 3]
    med = np.full(88, np.nan)
    for k in range(88):
        m = np.abs(g[:, 0] - k) <= 3
        if m.sum() >= 10:
            med[k] = np.median(g[m, 2])
    ok = np.where(np.isfinite(med))[0]
    med = np.interp(np.arange(88), ok, med[ok])
    return np.clip(med, 0.3, 4.0)


def n_strings(k):
    return 1 if k < 10 else (2 if k < 30 else 3)


def string_offsets(k, spread):
    n = n_strings(k) if STRINGS == "piano" else 1
    return np.array([0.0]) if n == 1 else np.linspace(-spread / 2, spread / 2, n)
OUT = f"{ROOT}/samples/osc_ceiling" + os.environ.get("TAG", "")
F0 = 440 * 2 ** ((np.arange(88) - 48) / 12)
B_KEYNET2 = torch.exp(torch.load(f"{ROOT}/runs/s1_key2_01/ckpt_60000.pt", map_location="cpu",
                                 weights_only=False)["ema"]["log_B"]).numpy().reshape(-1)[:88]


def fit_tuning(P, df, k):
    """Best (f0, B) for key k: sum of log power at its first partials (below 8 kHz)."""
    best = (-1e9, F0[k], B_KEYNET2[k])
    lp = np.log(P + 1e-20)
    for c in np.arange(-40, 40.5, 1.0):
        f0 = F0[k] * 2 ** (c / 1200)
        for b in B_KEYNET2[k] * np.geomspace(0.25, 4, 13):
            h = np.arange(1, 31)
            f = h * f0 * np.sqrt(1 + b * h ** 2)
            f = f[f < 8000]
            i = np.round(f / df).astype(int)
            s = np.mean([lp[j - 2:j + 3].max() for j in i])     # +-2 bins (0.5 Hz)
            if s > best[0]:
                best = (s, f0, b)
    return best[1], best[2]


def kernel():
    """Hann main lobe power vs. offset in bins, for a unit-amplitude sinusoid."""
    w = np.hanning(NW)
    over = 64
    W = np.abs(np.fft.rfft(w, NW * over)) / 2               # amplitude A -> |X| = A sum(w) / 2 at the peak
    d = np.arange(len(W)) / over
    return d, W ** 2


def run(ci, val):
    row = val.rows[ci]
    perf = load_performance(f"{ROOT}/data/maestro48s/midi/{row['id']}.midi")
    s0 = int((START - PRE) * SR)
    x = val.clip(ci, s0, int((PRE + SEC) * SR)).mean(0).astype(np.float64)      # mono
    t0 = START - PRE
    # 1. keys that may sound
    keys, first_on = [], {}
    for k in range(88):
        on = np.asarray(perf.onsets[k])
        m = (on > START - 8) & (on < START + SEC)
        if m.any():
            keys.append(k)
            inside = on[(on >= t0) & (on < START + SEC)]
            first_on[k] = inside.min() - t0 if len(inside) and not (on < t0).any() else 0.0
    # 2. tuning, from the whole 4 s
    L = len(x)
    P = np.abs(np.fft.rfft(x * np.hanning(L))) ** 2
    df = SR / L
    osc_f, osc_k, osc_h, osc_s = [], [], [], []
    if TUNING == "tables":
        from fit_tuning import year_table
        Tt = np.load(f"{ROOT}/data/tuning/tuning_smooth.npz")
        yi = [int(y) for y in Tt["years"]].index(int(year_table()[row["id"]]))
    det = detune_table()
    for k in keys:
        if TUNING == "tables":
            f0, b = F0[k] * 2 ** (Tt["cents_year"][yi, k] / 1200), Tt["B"][k]
        else:
            f0, b = fit_tuning(P, df, k)
        h = np.arange(1, CAP + 1)
        f = h * f0 * np.sqrt(1 + b * h ** 2)
        m = f < 20000
        so = 2 ** (string_offsets(k, det[k]) / 1200)
        osc_f += list(f[m]); osc_k += [k] * m.sum(); osc_h += list(h[m]); osc_s += [fi * so for fi in f[m]]
    osc_f, osc_k, osc_h = np.array(osc_f), np.array(osc_k), np.array(osc_h)
    J = len(osc_f)
    # 4. per-frame powers
    f, t, Z = stft(x, SR, window="hann", nperseg=NW, noverlap=NW - HOP, boundary="even", padded=True, scaling="spectrum")
    V = (np.abs(np.fft.rfft(np.zeros(1))) * 0)  # placeholder (unused)
    # scipy 'spectrum' scaling divides by sum(w); undo it to match the kernel
    V = (np.abs(Z) * np.hanning(NW).sum()) ** 2                  # [F, T]
    d, K = kernel()
    binw = SR / NW
    Wm = np.zeros((len(f), J))
    for j, fs in enumerate(osc_s):                              # strings share the partial's power
        for fsj in fs:
            off = np.abs(f - fsj) / binw
            Wm[:, j] += np.where(off < 4, np.interp(off, d, K), 0.0) / len(fs)
    mask = np.ones((J, len(t)))
    for j, k in enumerate(osc_k):
        mask[j, t < first_on[k] - 0.005] = 0
    Wt = torch.tensor(Wm, dtype=torch.float32)
    Vt = torch.tensor(V, dtype=torch.float32) + 1e-12
    X = torch.tensor(mask, dtype=torch.float32) * (Vt.mean() / max(1, J))
    den = Wt.sum(0)[:, None] + 1e-12
    for _ in range(300):
        X *= (Wt.T @ (Vt / (Wt @ X + 1e-12))) / den
    Xn = X.numpy()
    if PRUNE:   # drop partials whose loudest moment is not clearly above the local noise floor
        spec_mean = V.mean(1)
        floor = np.array([np.percentile(spec_mean[max(0, b - 20):b + 21], 10) for b in range(len(f))])
        peak = Xn.max(1) * K[0]                                 # power at the partial's own bin
        keep = peak > 10 ** (PRUNE / 10) * floor[np.clip(np.round(osc_f / binw).astype(int), 0, len(f) - 1)]
        Xn = Xn * keep[:, None]
    if SMOOTH > 1:  # smooth each partial's power over SMOOTH frames (zero phase)
        k = np.hanning(SMOOTH + 2)[1:-1]; k /= k.sum()
        Xn = np.stack([np.convolve(r, k, mode="same") for r in Xn]) * mask
    A = np.sqrt(Xn)                                            # [J, T] amplitude per frame
    # 5. resynthesis
    n = np.arange(L)
    tf = t * SR
    y = synth(A, osc_s, np.ones(J, bool), L, tf, ci)
    cut = slice(int(PRE * SR), int((PRE + SEC) * SR))
    return x[cut], y[cut], dict(keys=len(keys), osc=int((A.max(1) > 0).sum())), (A, osc_h, osc_s, osc_k, n, tf, None)


def synth(A, osc_s, use, L, tf, seed):
    """Strings of a partial start in phase (struck together), amplitude A / sqrt(n strings)."""
    rng = np.random.default_rng(seed)
    n = np.arange(L)
    y = np.zeros(L)
    for j in np.where(use)[0]:
        if A[j].max() <= 0:
            continue
        a = np.interp(n, tf, A[j]) / np.sqrt(len(osc_s[j]))
        ph = rng.uniform(0, 2 * np.pi)
        for fs in osc_s[j]:
            y += a * np.cos(2 * np.pi * fs * n / SR + ph)
    return y


def capped(A, osc_h, osc_s, cap, L, tf, seed):
    return synth(A, osc_s, osc_h <= cap, L, tf, seed)


BANDS = [(250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000)]


def sharp(y, sr):
    n = 12288 * sr // 48000
    f, _, Z = stft(y, sr, nperseg=n, noverlap=n - n // 8)
    dB = 10 * np.log10((np.abs(Z) ** 2).mean(1) + 1e-14)
    dfreq = f[1] - f[0]
    h, w, e = [], [], []
    for lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        if f[-1] < hi:
            h.append(np.nan); w.append(np.nan); continue
        x = dB[m]
        h.append(np.percentile(x, 97) - np.percentile(x, 50))
        pk, pr = find_peaks(x, prominence=10)
        top = pk[np.argsort(pr["prominences"])[-8:]] if len(pk) else []
        ws = []
        for p in top:
            l = p
            while l > 0 and x[l] > x[p] - 6: l -= 1
            r = p
            while r < len(x) - 1 and x[r] > x[p] - 6: r += 1
            ws.append((r - l) * dfreq)
        w.append(np.median(ws) if ws else np.nan)
    return np.array(h), np.array(w)


def band_energy(y):
    f, P = np.fft.rfftfreq(len(y), 1 / SR), np.abs(np.fft.rfft(y)) ** 2
    return np.array([P[(f >= lo) & (f < hi)].sum() for lo, hi in BANDS])


def main():
    os.makedirs(OUT, exist_ok=True)
    val = Corpus48(f"{ROOT}/data/maestro48s", "validation")
    S = {k: [] for k in ("real", "osc", "osc_cap16", "osc_cap32", "osc_cap64", "vocoder48", "gan05")}
    E = {k: [] for k in ("osc", "osc_cap16", "osc_cap32", "osc_cap64")}
    for ci in CLIPS:
        t = time.time()
        real, y, info, (A, osc_h, osc_s, osc_k, n, tf, _) = run(ci, val)
        print(f"clip {ci}: {info['keys']} keys, {info['osc']} oscillators, {time.time() - t:.0f} s", flush=True)
        sf.write(f"{OUT}/real_f{ci}.wav", real.astype(np.float32), SR)
        sf.write(f"{OUT}/osc_f{ci}.wav", y.astype(np.float32), SR)
        ys = {"real": real, "osc": y}
        cut = slice(int(PRE * SR), int((PRE + SEC) * SR))
        for cap in (16, 32, 64):
            ys[f"osc_cap{cap}"] = capped(A, osc_h, osc_s, cap, len(n), tf, ci)[cut]
        sf.write(f"{OUT}/osc_cap32_f{ci}.wav", ys["osc_cap32"].astype(np.float32), SR)
        Er = band_energy(real)
        for k, v in ys.items():
            S[k].append(sharp(v, SR))
            if k in E:
                E[k].append(10 * np.log10(band_energy(v) / Er))
        g = sf.read(f"{ROOT}/samples/v48_listen/s24000_f{ci}.wav")[0].mean(1)
        S["vocoder48"].append(sharp(g, SR))
        S["gan05"].append(sharp(sf.read(f"{ROOT}/samples/v48_listen/gan05_f{ci}.wav")[0], 16000))
    hdr = "".join(f"{f'{lo / 1000:g}-{hi / 1000:g}k':>10s}" for lo, hi in BANDS)
    print("\nline height above floor (dB), higher = sharper\n            " + hdr)
    for k, v in S.items():
        print(f"{k:12s}" + "".join(f"{x:10.1f}" for x in np.nanmean([a for a, _ in v], 0)))
    print("\nline width at -6 dB (Hz), lower = sharper\n            " + hdr)
    for k, v in S.items():
        print(f"{k:12s}" + "".join(f"{x:10.1f}" for x in np.nanmean([b for _, b in v], 0)))
    print("\nenergy carried vs. real (dB); the rest is left to the neural part\n            " + hdr)
    for k, v in E.items():
        print(f"{k:12s}" + "".join(f"{x:10.1f}" for x in np.mean(v, 0)))


if __name__ == "__main__":
    main()
