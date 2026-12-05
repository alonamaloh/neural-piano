"""Room tone of the renders vs the real recordings: level of the quiet stretch before each piece's
first note (from 0.1 s to 0.15 s before the first onset; pieces with at least 0.6 s of lead-in).

    python3 analysis/room_tone.py MODEL_DIR [MODEL_DIR ...]

Renders the lead-in plus 1 s with the C++ engine at Room & noise 100%, the piece's own year.
Reports levels per frequency band (A-weighting is not applied): the background the plugin should
reproduce at 100%.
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

TMP = os.environ.get("CLAUDE_JOB_DIR", "/tmp") + "/tmp/roomtone"
BANDS = [(50, 200), (200, 1000), (1000, 4000), (4000, 16000)]
SR = 48000


def levels(x):
    out = [10 * np.log10(np.mean(x ** 2) + 1e-20)]
    for lo, hi in BANDS:
        sos = butter(4, [lo, hi], btype="band", fs=SR, output="sos")
        out.append(10 * np.log10(np.mean(sosfilt(sos, x) ** 2) + 1e-20))
    return np.array(out)


def main():
    os.makedirs(TMP, exist_ok=True)
    rows = [r for r in csv.DictReader(open(f"{ROOT}/data/maestro48s/index.csv")) if r["split"] == "validation"]
    pieces = []
    for r in rows:
        perf = load_performance(f"{ROOT}/data/maestro48s/midi/{r['id']}.midi")
        first = min(o[0] for o in perf.onsets if len(o))
        if first >= 0.6:
            pieces.append((r["id"], perf, first))
    print(f"{len(pieces)} validation pieces with >= 0.6 s before the first note")
    real = []
    for pid, perf, first in pieces:
        a = np.load(f"{ROOT}/data/maestro48s/audio/{pid}.npy", mmap_mode="r")
        x = np.asarray(a[int(0.1 * SR):int((first - 0.15) * SR)], dtype=np.float32).mean(1) / 32768
        real.append(levels(x))
    real = np.array(real)
    hdr = "total  " + "  ".join(f"{lo}-{hi}" for lo, hi in BANDS)
    print(f"{'':28s} {hdr}")
    print(f"{'real recordings (median)':28s} " + "  ".join(f"{v:6.1f}" for v in np.median(real, 0)))
    for d in sys.argv[1:]:
        rend = []
        for pid, perf, first in pieces:
            evp, wav = f"{TMP}/{pid}.bin", f"{TMP}/{pid}_{os.path.basename(d.rstrip('/'))}.wav"
            write_events(perf_events(perf), evp)
            yi = YEARS.index(YEAR_OF[pid]) if pid in YEAR_OF else YEARS.index(str(YEAR_OF[int(pid)]))
            subprocess.run([f"{ROOT}/cpp/test_core", f"{d}/ko.bin", f"{d}/res.bin", evp, wav, "48000", "--block", "512",
                            "--seconds", f"{first + 1.0:.2f}", "--year", str(yi)], check=True, capture_output=True)
            x = sf.read(wav)[0].mean(1)
            rend.append(levels(x[int(0.1 * SR):int((first - 0.15) * SR)]))
        rend = np.array(rend)
        print(f"{d[-28:]:28s} " + "  ".join(f"{v:6.1f}" for v in np.median(rend, 0)) +
              "   (median of render - real per piece: " + " ".join(f"{v:+.1f}" for v in np.median(rend - real, 0)) + ")")


if __name__ == "__main__":
    main()
