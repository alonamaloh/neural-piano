"""Energy BETWEEN the partials (the "fill"): real vs the plugin and each of its parts, by octave.

    python3 analysis/gap_fill.py MODEL_DIR [engine flags...]

Clips: 8 validation pieces, 8 s from 30 s. STFT 4096 / hop 480 at 48 kHz (11.7 Hz bins). Active pitches per
frame from the MIDI: keys held, or released but within 4 s with the sustain pedal down, or struck within the
last 1.5 s. Every bin within +-60 cents of a partial (h 1..32) of an active key is masked; the "gap" level of an
octave band is the mean power of its unmasked bins, the "partial" level the mean of the masked ones.
Parts (C++ engine): all; oscillators only; hammer-and-key branch (noise network at Room & noise 0); room
branch (noise network at 100% minus at 0%, in power).
"""
import csv, math, os, subprocess, sys
import numpy as np
import soundfile as sf
from scipy.signal import stft

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import stage1
stage1.use_data(f"{ROOT}/data/maestro48s")
from stage1 import YEARS, YEAR_OF
from midi_features import load_performance
from export_chain import perf_events, write_events

TMP = os.environ.get("CLAUDE_JOB_DIR", "/tmp") + "/tmp/gap"
SR, START, DUR, HOPS = 48000, 30.0, 8.0, 480
T = np.load(f"{ROOT}/data/tuning/tuning_smooth.npz")
OCT = [(62.5, 125), (125, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000)]


def partial_freqs(k):
    f0 = 440 * 2 ** ((k - 48) / 12) * 2 ** (T["cents"][k] / 1200)
    h = np.arange(1, 33)
    return h * f0 * np.sqrt(1 + T["B"][k] * h * h)


def masks(perf, times, f):
    st, sv = perf.pedals[0]
    M = np.zeros((len(times), len(f)), bool)
    for k in range(88):
        fp = partial_freqs(k)
        near = np.zeros(len(f), bool)
        for fh in fp:
            near |= (f > fh * 2 ** (-0.05)) & (f < fh * 2 ** 0.05)
        for a, b in zip(perf.onsets[k], perf.offsets[k]):
            if b < times[0] - 5 or a > times[-1]: continue
            for i, t in enumerate(times):
                if t < a: continue
                held = t <= b
                ped = sv[max(np.searchsorted(st, t, side="right") - 1, 0)] > 0.3 and t - b < 4
                if held or ped or t - a < 1.5:
                    M[i] |= near
    return M


def spec(x):
    f, t, Z = stft(x, SR, nperseg=4096, noverlap=4096 - HOPS)
    return f, t, np.abs(Z.T) ** 2


def main():
    d, flags = sys.argv[1], sys.argv[2:]
    os.makedirs(TMP, exist_ok=True)
    rows = [r for r in csv.DictReader(open(f"{ROOT}/data/maestro48s/index.csv")) if r["split"] == "validation"
            and int(r["n_samples"]) > 60 * SR][::15][:8]
    acc = {k: [] for k in ("real", "all", "osc", "mech", "room")}
    pacc = {"real": [], "all": []}
    for r in rows:
        perf = load_performance(f"{ROOT}/data/maestro48s/midi/{r['id']}.midi")
        a = np.load(f"{ROOT}/data/maestro48s/audio/{r['id']}.npy", mmap_mode="r")
        real = np.asarray(a[int(START * SR):int((START + DUR) * SR)], dtype=np.float64).mean(1) / 32768
        write_events([e for e in perf_events(perf) if e[0] < START + DUR], f"{TMP}/e.bin")
        def render(*fl):
            subprocess.run([f"{ROOT}/cpp/test_core", f"{d}/ko.bin", f"{d}/res.bin", f"{TMP}/e.bin", f"{TMP}/r.wav", "48000",
                            "--block", "512", "--seconds", str(START + DUR), "--year", str(YEARS.index(YEAR_OF[r["id"]])), *flags, *fl],
                           check=True, capture_output=True)
            return sf.read(f"{TMP}/r.wav")[0][int(START * SR):].mean(1)
        parts = dict(real=real, all=render(), osc=render("--osc-only"), mech=render("--res-only", "--room", "0"))
        res1 = render("--res-only")
        f, t, _ = spec(real)
        S = {k: spec(v)[2] for k, v in parts.items()}
        S["room"] = np.maximum(spec(res1)[2] - S["mech"], 0)
        M = masks(perf, START + t, f)
        for k in acc:
            acc[k].append([10 * np.log10(np.mean(S[k][:, (f >= lo) & (f < hi)][~M[:, (f >= lo) & (f < hi)]]) + 1e-30) for lo, hi in OCT])
        for k in pacc:
            pacc[k].append([10 * np.log10(np.mean(S[k][:, (f >= lo) & (f < hi)][M[:, (f >= lo) & (f < hi)]]) + 1e-30) for lo, hi in OCT])
        print("done", r["id"], flush=True)
    A = {k: np.median(np.array(v), 0) for k, v in acc.items()}
    P = {k: np.median(np.array(v), 0) for k, v in pacc.items()}
    print("\nlevels in the GAPS between partials (dB, median over clips), by octave")
    print(f"{'':28s}" + "".join(f"{f'{int(lo)}-{int(hi)}':>11s}" for lo, hi in OCT))
    for k, lab in (("real", "real recording"), ("all", "plugin, all parts"), ("osc", "  oscillators (+ hall tail)"),
                   ("mech", "  hammer-and-key branch"), ("room", "  room branch")):
        print(f"{lab:28s}" + "".join(f"{v:11.1f}" for v in A[k]))
    print(f"{'plugin - real (gaps)':28s}" + "".join(f"{v:+11.1f}" for v in A["all"] - A["real"]))
    print(f"{'plugin - real (at partials)':28s}" + "".join(f"{v:+11.1f}" for v in P["all"] - P["real"]))


if __name__ == "__main__":
    main()
