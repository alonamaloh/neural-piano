"""Isolated notes, real vs rendered: partial levels (is the fundamental too weak?) and attack noise
(is there too much hammer/action noise?), by velocity and register.

    python3 analysis/note_compare.py MODEL_DIR [engine flags...]

Notes: up to 300 from all pieces (shuffled), keys C1..C6, held >= 0.6 s, sustain pedal up, no other onset within 1 s before
and 0.7 s after. Each is rendered alone (same key, velocity, year, duration) by the C++ engine.
  partials: FFT of 0.1-0.6 s after the onset; level of partial h (1-8) = peak power within +-1/4 semitone of
            its predicted frequency; reported as each partial's level relative to the note's total partial power.
  attack noise: 0-80 ms after the onset, power more than 3/4 semitone away from every partial (1-32),
            relative to the power at the partials, in the 500 Hz - 12 kHz range.
"""
import csv, math, os, subprocess, sys
import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import stage1
stage1.use_data(f"{ROOT}/data/maestro48s")
from stage1 import YEARS, YEAR_OF
from midi_features import load_performance
from export_chain import write_events, EVT_ON, EVT_OFF

TMP = os.environ.get("CLAUDE_JOB_DIR", "/tmp") + "/tmp/notecmp"
SR = 48000
T = np.load(f"{ROOT}/data/tuning/tuning_smooth.npz")
TY = [str(int(y)) for y in T["years"]]


def partials(k, year, H=32):
    c = T["cents_year"][TY.index(year)][k] if year in TY else T["cents"][k]
    f0 = 440 * 2 ** ((k - 48) / 12) * 2 ** (c / 1200)
    h = np.arange(1, H + 1)
    return h * f0 * np.sqrt(1 + T["B"][k] * h * h)


def spectrum(x, a, b, n=1 << 16):
    seg = x[int(a * SR):int(b * SR)]
    w = np.hanning(len(seg))
    S = np.abs(np.fft.rfft(seg * w, n)) ** 2
    return np.fft.rfftfreq(n, 1 / SR), S


def measure(x, k, year):
    fp = partials(k, year)
    f, S = spectrum(x, 0.1, 0.6)
    lv = []
    for fh in fp[:8]:
        m = (f > fh * 2 ** (-1 / 48)) & (f < fh * 2 ** (1 / 48))
        lv.append(S[m].max() if m.any() else 1e-30)
    lv = np.array(lv)
    rel = 10 * np.log10(lv / lv.sum())
    f, S = spectrum(x, 0.0, 0.08, n=1 << 14)
    band = (f > 500) & (f < 12000)
    near = np.zeros_like(f, bool)
    for fh in fp:
        near |= (f > fh * 2 ** (-3 / 48)) & (f < fh * 2 ** (3 / 48))
    noise = 10 * np.log10(S[band & ~near].sum() / max(S[band & near].sum(), 1e-30))
    return rel, noise


def notes():
    import random
    rows = list(csv.DictReader(open(f"{ROOT}/data/maestro48s/index.csv")))
    random.Random(0).shuffle(rows)
    out = []
    for r in rows:
        p = load_performance(f"{ROOT}/data/maestro48s/midi/{r['id']}.midi")
        allon = np.sort(np.concatenate([o for o in p.onsets if len(o)]))
        st, sv = p.pedals[0]
        if len(out) >= 300: break
        for k in range(3, 64):                                  # C1 .. C6
            for a, b, v in zip(p.onsets[k], p.offsets[k], p.velocities[k]):
                if b - a < 0.6 or a < 1.5: continue
                if ((allon > a - 1.0) & (allon < a + 0.7)).sum() != 1: continue
                i = np.searchsorted(st, a, side="right") - 1
                if sv[max(i, 0)] > 0.1 or np.any((st > a) & (st < a + 0.7) & (sv > 0.1)): continue
                out.append((r["id"], k, a, b, v, YEAR_OF[r["id"]]))
    return out


def main():
    d, flags = sys.argv[1], sys.argv[2:]
    os.makedirs(TMP, exist_ok=True)
    ns = notes()
    print(f"{len(ns)} isolated notes")
    R = []
    for pid, k, a, b, v, year in ns:
        x = np.load(f"{ROOT}/data/maestro48s/audio/{pid}.npy", mmap_mode="r")
        real = np.asarray(x[int(a * SR):int((a + 0.7) * SR)], dtype=np.float64).mean(1) / 32768
        write_events([(0.5, EVT_ON, k, float(v)), (0.5 + (b - a), EVT_OFF, k, 0.0)], f"{TMP}/e.bin")
        subprocess.run([f"{ROOT}/cpp/test_core", f"{d}/ko.bin", f"{d}/res.bin", f"{TMP}/e.bin", f"{TMP}/r.wav", "48000",
                        "--seconds", "1.3", "--year", str(YEARS.index(year)), *flags], check=True, capture_output=True)
        g = sf.read(f"{TMP}/r.wav")[0].mean(1)[int(0.5 * SR):int(1.2 * SR)]
        rr, nr = measure(real, k, year)
        rg, ng = measure(g, k, year)
        R.append((k, v, *(rg - rr), ng - nr, nr, ng))
    R = np.array(R)
    print("\npartial levels, render - real (dB), each relative to the note's total partial power")
    print(f"{'':22s}" + "".join(f"{f'h{h}':>7s}" for h in range(1, 9)) + "     n")
    for lab, m in (("all", np.ones(len(R), bool)), ("low bass C1-B1", R[:, 0] < 15), ("bass C2-B2", (R[:, 0] >= 15) & (R[:, 0] < 27)), ("middle C3-B4", (R[:, 0] >= 27) & (R[:, 0] < 51)),
                   ("treble C5-B5", R[:, 0] >= 51), ("soft (vel < 50)", R[:, 1] < 50 / 127), ("loud (vel >= 80)", R[:, 1] >= 80 / 127)):
        if m.sum() >= 5:
            print(f"  {lab:20s}" + "".join(f"{np.median(R[m, 2 + h]):+7.1f}" for h in range(8)) + f"  {m.sum():4d}")
    print("\nattack noise (0-80 ms, between the partials, relative to the partials), dB")
    for lab, lo, hi in (("vel < 40", 0, 40), ("40-60", 40, 60), ("60-80", 60, 80), ("80+", 80, 128)):
        m = (R[:, 1] >= lo / 127) & (R[:, 1] < hi / 127)
        if m.sum() >= 5:
            print(f"  {lab:10s} real {np.median(R[m, 11]):+6.1f}   render {np.median(R[m, 12]):+6.1f}   difference {np.median(R[m, 10]):+5.1f}   (n={m.sum()})")


if __name__ == "__main__":
    main()
