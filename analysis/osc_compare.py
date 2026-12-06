"""Where does the quality go? The C++ engine's oscillators (and full output) against the real recordings,
in the filter-bank domain (the validation's corr and dB error), on held-out clips.

    python3 analysis/osc_compare.py NAME=MODEL_DIR[:flags] ...
        flags (comma-separated) are passed to cpp/test_core, e.g. "old=cpp/models48:--osc-only"

Clips: 12 validation pieces, 4 s each from 30 s (1 s of warm-up for the filter bank is taken from before).
"""
import csv, math, os, subprocess, sys
import numpy as np
import soundfile as sf
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import stage1
stage1.use_data(f"{ROOT}/data/maestro48s")
from stage1 import YEARS, YEAR_OF
from midi_features import load_performance
from export_chain import perf_events, write_events
from logbank import LogBank, BANK48, NORM_MEAN, NORM_STD
from compare import corr

TMP = os.environ.get("CLAUDE_JOB_DIR", "/tmp") + "/tmp/osccmp"
SR, START, DUR = 48000, 30.0, 4.0
torch.set_num_threads(16)
BANK = LogBank(**BANK48)


def frames(x):
    """[n, 2] audio (1 s warm-up first) -> normalized log frames [T, 2, nb] after the warm-up."""
    with torch.no_grad():
        f = BANK.frames(torch.from_numpy(np.ascontiguousarray(x.T)).float())     # [2, T, nb] log power
    f = ((f - NORM_MEAN) / NORM_STD).numpy()
    return f.transpose(1, 0, 2)[SR // 96:]


def main():
    os.makedirs(TMP, exist_ok=True)
    rows = [r for r in csv.DictReader(open(f"{ROOT}/data/maestro48s/index.csv")) if r["split"] == "validation"]
    rows = [r for r in rows if int(r["n_samples"]) > (START + DUR + 1) * SR][::max(1, len(rows) // 12)][:12]
    real = {}
    for r in rows:
        a = np.load(f"{ROOT}/data/maestro48s/audio/{r['id']}.npy", mmap_mode="r")
        real[r["id"]] = frames(np.asarray(a[int((START - 1) * SR):int((START + DUR) * SR)], dtype=np.float32) / 32768)
        write_events([e for e in perf_events(load_performance(f"{ROOT}/data/maestro48s/midi/{r['id']}.midi")) if e[0] < START + DUR],
                     f"{TMP}/{r['id']}.bin")
    print(f"{len(rows)} clips of {DUR:.0f} s")
    for spec in sys.argv[1:]:
        name, rest = spec.split("=", 1)
        d, _, fl = rest.partition(":")
        flags = [x for x in fl.split(",") if x]
        flags = [y for x in flags for y in x.split(" ")]
        cs, es = [], []
        for r in rows:
            w = f"{TMP}/{r['id']}_{name}.wav"
            subprocess.run([f"{ROOT}/cpp/test_core", f"{d}/ko.bin", f"{d}/res.bin", f"{TMP}/{r['id']}.bin", w, "48000",
                            "--block", "512", "--seconds", f"{START + DUR:.2f}", "--year", str(YEARS.index(YEAR_OF[r['id']])), *flags],
                           check=True, capture_output=True)
            y = sf.read(w, dtype="float32")[0][int((START - 1) * SR):int((START + DUR) * SR)]
            G, R = frames(y), real[r["id"]]
            n = min(len(G), len(R))
            cs.append(np.mean([corr(G[:n, c], R[:n, c]) for c in range(2)]))
            es.append(np.abs(G[:n] - R[:n]).mean() * 3 * 10 / math.log(10))
        print(f"{name:34s} corr {np.mean(cs):+.3f}   dB err {np.mean(es):.2f}")


if __name__ == "__main__":
    main()
