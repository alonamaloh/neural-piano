"""Energy in the "skirt" next to each partial (pitched noise), real vs rendered, early in the note vs later.

    python3 analysis/partial_skirt.py MODEL_DIR [engine flags...]

Isolated notes as analysis/note_compare.py. For partials 1-6, in two windows (attack: 0-60 ms; later: 200-400 ms):
skirt = power between 30 and 100 cents from the partial (both sides), relative to the power within 30 cents
(the line itself). FFT with zero padding (Hann window over the time window). Reported: median dB by window,
real vs render, for the fundamental and for partials 2-6.
"""
import os, subprocess, sys
import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/analysis")
import note_compare as nc
from export_chain import write_events, EVT_ON, EVT_OFF


def skirt(x, k, year, a, b):
    seg = x[int(a * nc.SR):int(b * nc.SR)]
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 1 << 17)) ** 2
    f = np.fft.rfftfreq(1 << 17, 1 / nc.SR)
    out = []
    for fh in nc.partials(k, year, 6):
        c = 1200 * np.log2(np.maximum(f, 1) / fh)
        line = S[np.abs(c) < 30].sum(); sk = S[(np.abs(c) >= 30) & (np.abs(c) < 100)].sum()
        out.append(10 * np.log10(sk / max(line, 1e-30) + 1e-30))
    return np.array(out)


def main():
    d, flags = sys.argv[1], sys.argv[2:]
    os.makedirs(nc.TMP, exist_ok=True)
    R = []
    for pid, k, a, b, v, year in nc.notes()[:150]:
        x = np.load(f"{nc.ROOT}/data/maestro48s/audio/{pid}.npy", mmap_mode="r")
        real = np.asarray(x[int(a * nc.SR):int((a + 0.7) * nc.SR)], dtype=np.float64).mean(1) / 32768
        write_events([(0.5, EVT_ON, k, float(v)), (0.5 + (b - a), EVT_OFF, k, 0.0)], f"{nc.TMP}/e.bin")
        subprocess.run([f"{nc.ROOT}/cpp/test_core", f"{d}/ko.bin", f"{d}/res.bin", f"{nc.TMP}/e.bin", f"{nc.TMP}/r.wav", "48000",
                        "--seconds", "1.3", "--year", str(nc.YEARS.index(year)), *flags], check=True, capture_output=True)
        g = sf.read(f"{nc.TMP}/r.wav")[0].mean(1)[int(0.5 * nc.SR):int(1.2 * nc.SR)]
        R.append((k, v, skirt(real, k, year, 0.0, 0.06), skirt(g, k, year, 0.0, 0.06), skirt(real, k, year, 0.2, 0.4), skirt(g, k, year, 0.2, 0.4)))
    print(f"{len(R)} isolated notes; skirt (30-100 cents from the partial) relative to the line (within 30 cents), dB")
    for lab, sel in (("all", lambda r: True), ("loud (vel >= 60)", lambda r: r[1] >= 60 / 127), ("soft (vel < 45)", lambda r: r[1] < 45 / 127)):
        rs = [r for r in R if sel(r)]
        if len(rs) < 5: continue
        g = lambda i, h: np.median([r[i][h] for r in rs]) if h == 0 else np.median([np.mean(r[i][1:]) for r in rs])
        print(f"  {lab:17s} (n={len(rs):3d})  attack 0-60 ms: fundamental real {g(2,0):6.1f} / ours {g(3,0):6.1f};  partials 2-6 real {g(2,1):6.1f} / ours {g(3,1):6.1f}")
        print(f"  {'':17s}            later 200-400 ms: fundamental real {g(4,0):6.1f} / ours {g(5,0):6.1f};  partials 2-6 real {g(4,1):6.1f} / ours {g(5,1):6.1f}")


if __name__ == "__main__":
    main()
