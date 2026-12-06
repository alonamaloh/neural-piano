"""Overall level of the plugin's output vs the real recordings, per recording year and by loudness.

    python3 analysis/level_by_year.py MODEL_DIR [--reverb R]

For 4 validation pieces per year, 8 s from 30 s and 8 s from 90 s: render (C++ engine, the piece's year)
minus real, in dB, for the whole clip; also split by the real clip's loudness (quiet / loud half).
"""
import csv, os, subprocess, sys
import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import stage1
stage1.use_data(f"{ROOT}/data/maestro48s")
from stage1 import YEARS, YEAR_OF
from midi_features import load_performance
from export_chain import perf_events, write_events

TMP = os.environ.get("CLAUDE_JOB_DIR", "/tmp") + "/tmp/lvl"
SR, DUR = 48000, 8.0


def main():
    d = sys.argv[1]
    extra = sys.argv[2:]
    os.makedirs(TMP, exist_ok=True)
    rows = [r for r in csv.DictReader(open(f"{ROOT}/data/maestro48s/index.csv")) if r["split"] == "validation"
            and int(r["n_samples"]) > 100 * SR]
    res = []
    for y in YEARS:
        for r in [r for r in rows if YEAR_OF[r["id"]] == y][:4]:
            perf = load_performance(f"{ROOT}/data/maestro48s/midi/{r['id']}.midi")
            a = np.load(f"{ROOT}/data/maestro48s/audio/{r['id']}.npy", mmap_mode="r")
            evp, w = f"{TMP}/ev.bin", f"{TMP}/r.wav"
            write_events([e for e in perf_events(perf) if e[0] < 90 + DUR], evp)
            subprocess.run([f"{ROOT}/cpp/test_core", f"{d}/ko.bin", f"{d}/res.bin", evp, w, "48000", "--block", "512",
                            "--seconds", str(90 + DUR), "--year", str(YEARS.index(y)), *extra], check=True, capture_output=True)
            g = sf.read(w, dtype="float32")[0]
            for t0 in (30.0, 90.0):
                s = slice(int(t0 * SR), int((t0 + DUR) * SR))
                re = np.asarray(a[s], dtype=np.float32) / 32768
                lr, lg = 10 * np.log10(np.mean(re ** 2) + 1e-20), 10 * np.log10(np.mean(g[s] ** 2) + 1e-20)
                res.append((y, lr, lg - lr))
    R = np.array([(float(y), lr, d_) for y, lr, d_ in res])
    med = np.median(R[:, 1])
    print(f"render - real, overall level (dB), {len(R)} clips; median real level {med:.1f} dB")
    for y in YEARS:
        m = R[:, 0] == float(y)
        q, l = m & (R[:, 1] < med), m & (R[:, 1] >= med)
        print(f"  {y}: all {np.median(R[m, 2]):+5.1f}   quiet clips {np.median(R[q, 2]) if q.any() else np.nan:+5.1f}"
              f"   loud clips {np.median(R[l, 2]) if l.any() else np.nan:+5.1f}   (n={m.sum()})")
    q, l = R[:, 1] < med, R[:, 1] >= med
    print(f"  ALL: {np.median(R[:, 2]):+5.1f}   quiet {np.median(R[q, 2]):+5.1f}   loud {np.median(R[l, 2]):+5.1f}")
    c = np.polyfit(R[:, 1], R[:, 2], 1)
    print(f"  trend: render - real = {c[0]:+.2f} x (real level) {c[1]:+.1f}  (0 slope = no loudness dependence)")


if __name__ == "__main__":
    main()
