"""Fastest sustain-pedal presses in MAESTRO: do they make a sound?

A press: sustain goes from <= 0.1 to >= 0.9. Speed: time between the last
<= 0.1 value and the first >= 0.9 value. Only presses with no note onset
within -0.3..+0.3 s and the pedal up for >= 0.3 s before (dampers down).
Prints levels in 50 ms windows around each press (all bands, and < 150 Hz,
where a thud would be), and writes 48 kHz stereo clips (-1..+1.5 s) to
samples/pedal_stomps/.
"""
import csv, os, sys
from multiprocessing import Pool
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from midi_features import load_performance

D16 = f"{ROOT}/data/maestro16k"


def presses(fid):
    perf = load_performance(f"{D16}/midi/{fid}.midi")
    t, v = perf.pedals[0]
    on = np.sort(np.concatenate([np.asarray(o) for o in perf.onsets]))
    out = []
    for i in range(1, len(v)):
        if v[i] >= 0.9 and v[i - 1] < 0.9:
            j = i - 1
            while j > 0 and v[j] > 0.1:
                j -= 1
            if v[j] > 0.1 or t[i] - t[j] > 0.2:
                continue
            up_since = t[j - 1] if j > 0 else 0.0       # previous event: pedal was <= 0.1 from at least here
            k = j
            while k > 0 and v[k - 1] <= 0.1:
                k -= 1
            if t[j] - t[k] < 0.3:
                continue
            near = np.sum(np.abs(on - t[j]) < 0.3)
            out.append((t[i] - t[j], fid, t[j], near))
    return out


def levels(a, t0, sr=16000):
    """dB per 50 ms window from -0.25 to +0.35 s, broadband and < 150 Hz."""
    lo = sosfilt(butter(4, 150, "lowpass", fs=sr, output="sos"), a)
    w = int(0.05 * sr)
    res = []
    for x in (a, lo):
        r = []
        for s in np.arange(-0.25, 0.35, 0.05):
            i = int((t0 + s) * sr)
            r.append(10 * np.log10(np.mean(x[i:i + w] ** 2) + 1e-12))
        res.append(r)
    return res


def main():
    with open(f"{D16}/index.csv") as f:
        ids = [r["id"] for r in csv.DictReader(f)]
    with Pool(8) as p:
        allp = [x for r in p.map(presses, ids) for x in r]
    print(f"{len(allp)} clean presses (pedal up >= 0.3 s before, <= 0.2 s to go down)")
    iso = sorted(x for x in allp if x[3] == 0)
    print(f"{len(iso)} with no note onset within 0.3 s\n")
    times = np.arange(-0.25, 0.35, 0.05)
    out = f"{ROOT}/samples/pedal_stomps"
    os.makedirs(out, exist_ok=True)
    print("window start (s, 0 = pedal starts moving):  " + " ".join(f"{s:+5.2f}" for s in times))
    for n, (dt, fid, t0, _) in enumerate(iso[:5]):
        a = np.load(f"{D16}/audio/{fid}.npy").astype(np.float32) / 32768
        full, low = levels(a, t0)
        print(f"#{n + 1} file {fid} at {t0:7.2f} s, 0->127 in {dt * 1000:3.0f} ms")
        print("   all bands dB  " + " ".join(f"{x:5.0f}" for x in full))
        print("   < 150 Hz dB   " + " ".join(f"{x:5.0f}" for x in low))
        b = np.load(f"{ROOT}/data/maestro48s/audio/{fid}.npy", mmap_mode="r")
        i0 = max(0, int((t0 - 1.0) * 48000))
        sf.write(f"{out}/{n + 1}_{fid}_{t0:.2f}s.wav", np.asarray(b[i0:i0 + int(2.5 * 48000)]), 48000)
    d = np.array([x[0] for x in iso])
    print(f"\nspeed of isolated presses: median {np.median(d) * 1000:.0f} ms, "
          f"{np.mean(d <= 0.03) * 100:.0f}% within 30 ms, {np.mean(d <= 0.06) * 100:.0f}% within 60 ms")


if __name__ == "__main__":
    main()
