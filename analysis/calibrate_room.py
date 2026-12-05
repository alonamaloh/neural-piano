"""Per-band calibration of the room branch (resid2.AmbientBranch), so that "Room & noise" at 100%
reproduces the real recordings' room tone.

Room tone: the quiet stretch before each validation piece's first note (as analysis/room_tone.py).
In each of the room branch's 24 bands (resid2.band_filters), per piece:
    real  = power of the recording
    on    = power of the engine's output, Room & noise 100%   (room branch + everything else)
    off   = power of the engine's output, Room & noise 0%     (everything else)
The room branch's own power is on - off (independent noises add in power), so the gain that makes
the render match is  g^2 = (real - off) / (on - off).  The median of log g^2 over the FIT pieces
(every other piece) is folded into the room branch's last bias (log amplitude: + log g). The other
pieces check it.

    python3 analysis/calibrate_room.py RESID_CKPT MODEL_DIR OUT_CKPT
        MODEL_DIR: ko.bin + res.bin exported from RESID_CKPT (for the renders)
"""
import csv, math, os, subprocess, sys

import numpy as np
import soundfile as sf
import torch
from scipy.signal import sosfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import stage1
stage1.use_data(f"{ROOT}/data/maestro48s")
from stage1 import YEARS, YEAR_OF
from midi_features import load_performance
from export_chain import perf_events, write_events
from resid2 import band_filters, band_edges, N_BANDS

TMP = os.environ.get("CLAUDE_JOB_DIR", "/tmp") + "/tmp/calroom"
SR = 48000
SOS = band_filters()


def band_powers(x):
    return np.array([np.mean(sosfilt(s, x) ** 2) for s in SOS]) + 1e-20


def pieces():
    rows = [r for r in csv.DictReader(open(f"{ROOT}/data/maestro48s/index.csv")) if r["split"] == "validation"]
    out = []
    for r in rows:
        perf = load_performance(f"{ROOT}/data/maestro48s/midi/{r['id']}.midi")
        first = min(o[0] for o in perf.onsets if len(o))
        if first >= 0.6:
            out.append((r["id"], perf, first))
    return out


def measure(model_dir, ps):
    """-> real, on, off: [n_pieces, 2 channels, N_BANDS] powers."""
    os.makedirs(TMP, exist_ok=True)
    R, ON, OFF = [], [], []
    for pid, perf, first in ps:
        a, b = int(0.1 * SR), int((first - 0.15) * SR)
        x = np.asarray(np.load(f"{ROOT}/data/maestro48s/audio/{pid}.npy", mmap_mode="r")[a:b], dtype=np.float64) / 32768
        R.append([band_powers(x[:, c]) for c in range(2)])
        evp = f"{TMP}/{pid}.bin"
        write_events(perf_events(perf), evp)
        yi = YEARS.index(YEAR_OF[pid])
        res = []
        for room in ("1", "0"):
            w = f"{TMP}/{pid}_{room}.wav"
            subprocess.run([f"{ROOT}/cpp/test_core", f"{model_dir}/ko.bin", f"{model_dir}/res.bin", evp, w, "48000",
                            "--block", "512", "--seconds", f"{first + 0.5:.2f}", "--year", str(yi), "--room", room],
                           check=True, capture_output=True)
            y = sf.read(w)[0][a:b]
            res.append([band_powers(y[:, c]) for c in range(2)])
        ON.append(res[0]); OFF.append(res[1])
    return np.array(R), np.array(ON), np.array(OFF)


def report(tag, R, ON, OFF, idx):
    d = 10 * np.log10(ON[idx] / R[idx])                                  # render - real, dB
    med = np.median(d, (0, 1))
    e = band_edges()
    groups = [(40, 200), (200, 1000), (1000, 4000), (4000, 22000)]
    s = "  ".join(f"{lo}-{hi} Hz {np.median(med[(e[:-1] >= lo * 0.99) & (e[:-1] < hi)]):+5.1f}" for lo, hi in groups)
    print(f"{tag}: render - real room tone, median per band group: {s}")
    return med


def main():
    ck_in, model_dir, ck_out = sys.argv[1:4]
    ps = pieces()
    fit, chk = list(range(0, len(ps), 2)), list(range(1, len(ps), 2))
    print(f"{len(ps)} pieces: fit on {len(fit)}, check on {len(chk)}")
    R, ON, OFF = measure(model_dir, ps)
    report("before, fit pieces  ", R, ON, OFF, fit)
    report("before, check pieces", R, ON, OFF, chk)
    room = np.maximum(ON - OFF, 1e-3 * ON)                              # the room branch's own power
    want = np.maximum(R - OFF, 0.05 * R)                                 # what it should be (other parts can't shrink)
    lg2 = np.median(np.log(want[fit] / room[fit]), 0)                    # [2, N_BANDS] log g^2
    lg2 = np.clip(lg2, math.log(10 ** (-12 / 10)), math.log(10 ** (12 / 10)))   # at most +-12 dB
    print("gain per band (dB), L:", " ".join(f"{v:+.1f}" for v in 10 * lg2[0] / math.log(10)))
    print("gain per band (dB), R:", " ".join(f"{v:+.1f}" for v in 10 * lg2[1] / math.log(10)))
    # predicted result on the check pieces: room power scaled by g^2
    pred = OFF + room * np.exp(lg2)[None]
    report("after (predicted), check pieces", R, pred, OFF, chk)
    ck = torch.load(ck_in, map_location="cpu", weights_only=False)
    for key in ("ema_amb", "amb"):
        if key in ck:
            b = ck[key]["mlp.3.bias"].view(2, N_BANDS)
            b += torch.tensor(lg2 / 2, dtype=b.dtype)                    # log amplitude += log g
    ck["room_calibration_db"] = (10 * lg2 / math.log(10)).tolist()
    torch.save(ck, ck_out)
    print("wrote", ck_out)


if __name__ == "__main__":
    main()
