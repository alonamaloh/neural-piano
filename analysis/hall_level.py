"""How loud is the hall, real vs our imitation? Measured on the same release moments of the same pieces.

    python3 analysis/hall_level.py MODEL_DIR [--reverb R] [--files N] [--out runs/x/hall_level.npz]

Release moments (as analysis/fit_reverb.py): the last held key is released with the sustain pedal up and no key is
pressed or held for the next 0.9 s; only moments in the first 60 s of each piece (renders stay short). For each moment
and octave band (125 Hz - 8 kHz): the level 0.15-0.45 s after the release (mostly the hall: the damper has stopped the
string) minus the level 0.12-0.02 s before it (the note), in the real recording and in our render of the same MIDI
(C++ engine, the piece's year, Reverb R). Reports median (ours - real) per year and band: the correction for the hall
tail's level (room_logr), in dB.
"""
import csv, os, subprocess, sys
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import stage1
stage1.use_data(f"{ROOT}/data/maestro48s")
from stage1 import YEARS, YEAR_OF
from midi_features import load_performance
from export_chain import perf_events, write_events

TMP = os.environ.get("CLAUDE_JOB_DIR", "/tmp") + "/tmp/hall"
SR = 48000
BANDS = [(125, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]
SOS = [butter(4, b, btype="band", fs=SR, output="sos") for b in BANDS]


def moments(perf, t_max=60.0):
    ons = [(a, b) for k in range(88) for a, b in zip(perf.onsets[k], perf.offsets[k])]
    st, sv = perf.pedals[0]
    out = []
    for a, b in ons:
        if b > t_max or b < 2.0: continue
        if any(a2 <= b + 0.9 and b2 > b for a2, b2 in ons if (a2, b2) != (a, b)): continue      # another key down then
        if sv[max(np.searchsorted(st, b, side="right") - 1, 0)] > 0.1: continue                  # pedal down at release
        if np.any((st > b - 0.2) & (st < b + 0.9) & (sv > 0.1)): continue
        out.append(b)
    return sorted(set(np.round(out, 3)))


def drops(x, ts):
    res = []
    for sos in SOS:
        y = sosfilt(sos, x)
        row = []
        for t in ts:
            before = np.mean(y[int((t - 0.12) * SR):int((t - 0.02) * SR)] ** 2)
            after = np.mean(y[int((t + 0.15) * SR):int((t + 0.45) * SR)] ** 2)
            row.append(10 * np.log10((after + 1e-20) / (before + 1e-20)))
        res.append(row)
    return np.array(res).T                                                      # [moments, bands]


def main():
    d = sys.argv[1]
    rv = sys.argv[sys.argv.index("--reverb") + 1] if "--reverb" in sys.argv else "1.0"
    nf = int(sys.argv[sys.argv.index("--files") + 1]) if "--files" in sys.argv else 120
    outp = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    os.makedirs(TMP, exist_ok=True)
    rows = list(csv.DictReader(open(f"{ROOT}/data/maestro48s/index.csv")))
    rng = np.random.default_rng(0); rng.shuffle(rows)
    per_year = {}
    used = 0
    for r in rows:
        if used >= nf: break
        perf = load_performance(f"{ROOT}/data/maestro48s/midi/{r['id']}.midi")
        ts = moments(perf)
        if not ts: continue
        used += 1
        t_end = max(ts) + 1.0
        a = np.load(f"{ROOT}/data/maestro48s/audio/{r['id']}.npy", mmap_mode="r")
        real = np.asarray(a[:int(t_end * SR)], dtype=np.float64).mean(1) / 32768
        write_events([e for e in perf_events(perf) if e[0] < t_end], f"{TMP}/e.bin")
        y = YEAR_OF[r["id"]]
        subprocess.run([f"{ROOT}/cpp/test_core", f"{d}/ko.bin", f"{d}/res.bin", f"{TMP}/e.bin", f"{TMP}/r.wav", "48000", "--block", "512",
                        "--seconds", f"{t_end:.2f}", "--year", str(YEARS.index(y)), "--reverb", rv], check=True, capture_output=True)
        g = sf.read(f"{TMP}/r.wav")[0].mean(1)
        per_year.setdefault(y, []).append(drops(g, ts) - drops(real, ts))
    print(f"{used} pieces; ours - real, drop from the note to 0.15-0.45 s after release (dB; negative = our hall too quiet)")
    print(f"{'year':6s}" + "".join(f"{f'{lo}-{hi}':>11s}" for lo, hi in BANDS) + "   moments")
    allv, table = [], {}
    for y in sorted(per_year):
        v = np.concatenate(per_year[y]); allv.append(v)
        table[y] = np.median(v, 0)
        print(f"{y:6s}" + "".join(f"{x:11.1f}" for x in table[y]) + f"   {len(v)}")
    v = np.concatenate(allv)
    print(f"{'all':6s}" + "".join(f"{x:11.1f}" for x in np.median(v, 0)) + f"   {len(v)}")
    if outp:
        np.savez(outp, years=np.array(sorted(table)), corr=np.array([table[y] for y in sorted(table)]), bands=np.array(BANDS),
                 all=np.median(v, 0), counts=np.array([len(np.concatenate(per_year[y])) for y in sorted(table)]))


if __name__ == "__main__":
    main()
