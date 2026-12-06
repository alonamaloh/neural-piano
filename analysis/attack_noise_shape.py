"""The character of the attack noise: real vs rendered, by frequency band and time after the onset.

    python3 analysis/attack_noise_shape.py MODEL_DIR [engine flags...]

Isolated notes as analysis/note_compare.py (first 150). Noise = power more than 3/4 semitone away from every partial
(1-32) of the note, per octave band, in three windows after the onset: 0-10 ms, 10-30 ms, 30-80 ms (Hann windows,
zero-padded FFT). Each is reported relative to the note's partial power 30-80 ms after the onset (the tone), as
median dB over the notes, real and rendered, so the comparison is about the noise's share and shape, not the level.
"""
import os, subprocess, sys
import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/analysis")
import note_compare as nc
from export_chain import write_events, EVT_ON, EVT_OFF

BANDS = [(125, 500), (500, 2000), (2000, 8000), (8000, 16000)]
WINS = [(0.0, 0.010), (0.010, 0.030), (0.030, 0.080)]


def measure(x, k, year):
    fp = nc.partials(k, year)
    out, tone = [], None
    for a, b in WINS:
        seg = x[int(a * nc.SR):int(b * nc.SR)]
        S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 1 << 14)) ** 2 / len(seg)
        f = np.fft.rfftfreq(1 << 14, 1 / nc.SR)
        near = np.zeros_like(f, bool)
        for fh in fp:
            near |= (f > fh * 2 ** (-3 / 48)) & (f < fh * 2 ** (3 / 48))
        out.append([S[(f >= lo) & (f < hi) & ~near].sum() for lo, hi in BANDS])
        if (a, b) == WINS[-1]:
            tone = S[near].sum()
    return 10 * np.log10(np.array(out) / max(tone, 1e-30) + 1e-30)          # [window, band]


def main():
    d, flags = sys.argv[1], sys.argv[2:]
    os.makedirs(nc.TMP, exist_ok=True)
    Rr, Rg = [], []
    for pid, k, a, b, v, year in nc.notes()[:150]:
        x = np.load(f"{nc.ROOT}/data/maestro48s/audio/{pid}.npy", mmap_mode="r")
        real = np.asarray(x[int((a - 0.002) * nc.SR):int((a + 0.2) * nc.SR)], dtype=np.float64).mean(1) / 32768
        write_events([(0.5, EVT_ON, k, float(v)), (0.5 + (b - a), EVT_OFF, k, 0.0)], f"{nc.TMP}/e.bin")
        subprocess.run([f"{nc.ROOT}/cpp/test_core", f"{d}/ko.bin", f"{d}/res.bin", f"{nc.TMP}/e.bin", f"{nc.TMP}/r.wav", "48000",
                        "--seconds", "1.0", "--year", str(nc.YEARS.index(year)), *flags], check=True, capture_output=True)
        g = sf.read(f"{nc.TMP}/r.wav")[0].mean(1)[int(0.498 * nc.SR):int(0.7 * nc.SR)]
        Rr.append(measure(real, k, year)); Rg.append(measure(g, k, year))
    Rr, Rg = np.median(np.array(Rr), 0), np.median(np.array(Rg), 0)
    print(f"{len(nc.notes()[:150])} notes. Attack noise between the partials, relative to the tone at 30-80 ms (dB, median)")
    print(f"{'':12s}" + "".join(f"{f'{lo}-{hi} Hz':>26s}" for lo, hi in BANDS))
    print(f"{'':12s}" + "".join(f"{'real':>9s}{'ours':>9s}{'diff':>8s}" for _ in BANDS))
    for i, (a, b) in enumerate(WINS):
        print(f"{int(a*1000):3d}-{int(b*1000):3d} ms  " + "".join(f"{Rr[i, j]:9.1f}{Rg[i, j]:9.1f}{Rg[i, j] - Rr[i, j]:+8.1f}" for j in range(len(BANDS))))


if __name__ == "__main__":
    main()
