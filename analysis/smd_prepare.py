"""SMD v2 -> data/smd48 (same layout as data/maestro48s) + MIDI/audio alignment check.

    python3 analysis/smd_prepare.py convert     # 48 kHz stereo int16 .npy, MIDI, index.csv (5 pieces held out)
    python3 analysis/smd_prepare.py align       # onset-detection lag of the audio behind the MIDI, SMD vs MAESTRO

Alignment: spectral-flux onset strength (5 ms hop, 1-8 kHz where hammer attacks are sharp) against
the MIDI note onsets: (1) per piece, the lag that best lines up flux with the onsets (cross-correlation,
-60..+60 ms); (2) per note (notes with no other onset within 80 ms), the lag of the flux peak nearest the
onset, by velocity. The same measurement on MAESTRO files is the control (MAESTRO is aligned to ~ms).
"""
import csv, glob, os, sys
from multiprocessing import Pool
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from midi_features import load_performance

RAW, OUT = f"{ROOT}/data/smd_raw", f"{ROOT}/data/smd48"
VALID = ("Chopin", "Beethoven", "Mozart", "Schubert", "Liszt")       # first piece of each of these is held out


def convert():
    os.makedirs(f"{OUT}/audio", exist_ok=True); os.makedirs(f"{OUT}/midi", exist_ok=True)
    wavs = sorted(glob.glob(f"{RAW}/wav_44100_stereo/*.wav"))
    held, rows = set(), []
    for i, w in enumerate(wavs):
        base = os.path.splitext(os.path.basename(w))[0]
        comp = base.split("_")[0]
        split = "train"
        if comp in VALID and comp not in held:
            split = "validation"; held.add(comp)
        x, sr = sf.read(w, dtype="float64")
        assert sr == 44100
        y = resample_poly(x, 160, 147, axis=0)
        peak = float(np.abs(y).max())
        np.save(f"{OUT}/audio/{i:04d}.npy", np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16))
        os.system(f'cp "{RAW}/midi/{base}.mid" "{OUT}/midi/{i:04d}.midi"')
        rows.append(dict(id=f"{i:04d}", split=split, n_samples=len(y), sr=48000, composer=comp, title=base, peak=f"{peak:.4f}"))
        print(f"{i:04d} {split:10s} {base}  {len(y)/48000/60:.1f} min  peak {peak:.3f}", flush=True)
    with open(f"{OUT}/index.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


def flux(audio, sr=48000):
    x = audio.astype(np.float32).mean(1) / 32768 if audio.ndim == 2 else audio
    hop = sr // 200
    f, t, Z = stft(x, sr, nperseg=1024, noverlap=1024 - hop)
    band = (f >= 1000) & (f <= 8000)
    L = np.log1p(1000 * np.abs(Z[band]))
    d = np.maximum(np.diff(L, axis=1), 0).sum(0)
    return np.concatenate([[0], d]), t                                  # strength per frame, frame times


def lags(args):
    audio_path, midi_path = args
    a = np.load(audio_path, mmap_mode="r")
    n = min(len(a), 48000 * 120)
    fl, t = flux(np.asarray(a[:n]))
    perf = load_performance(midi_path)
    ons = []
    for k in range(88):
        for o, v in zip(perf.onsets[k], perf.velocities[k]):
            if o < n / 48000 - 0.2:
                ons.append((o, v))
    ons.sort()
    on_t = np.array([o for o, _ in ons]); on_v = np.array([v for _, v in ons])
    imp = np.zeros_like(fl)
    for o, v in ons:
        i = int(round(o * 200))
        if i < len(imp): imp[i] += v
    best, bl = -1e9, 0
    for L in range(-12, 13):                                           # -60..+60 ms in 5 ms steps
        c = np.dot(np.roll(imp, L), fl)
        if c > best: best, bl = c, L
    per = []
    for j, (o, v) in enumerate(ons):
        if (j > 0 and o - on_t[j - 1] < 0.08) or (j + 1 < len(on_t) and on_t[j + 1] - o < 0.08):
            continue
        i0, i1 = int((o - 0.03) * 200), int((o + 0.06) * 200)
        if i0 < 0 or i1 >= len(fl): continue
        pk = i0 + int(np.argmax(fl[i0:i1]))
        per.append((v, (pk - o * 200) * 5.0))
    return bl * 5.0, per


def align():
    smd = [(f"{OUT}/audio/{r['id']}.npy", f"{OUT}/midi/{r['id']}.midi") for r in csv.DictReader(open(f"{OUT}/index.csv"))]
    mae_rows = [r for r in csv.DictReader(open(f"{ROOT}/data/maestro48s/index.csv")) if r["split"] == "validation"][:40]
    mae = [(f"{ROOT}/data/maestro48s/audio/{r['id']}.npy", f"{ROOT}/data/maestro48s/midi/{r['id']}.midi") for r in mae_rows]
    with Pool(8) as p:
        rs, rm = p.map(lags, smd), p.map(lags, mae)
    for name, res in (("SMD", rs), ("MAESTRO (control)", rm)):
        g = np.array([x[0] for x in res])
        per = np.array([y for x in res for y in x[1]])
        print(f"\n{name}: per-piece lag of audio behind MIDI (ms): median {np.median(g):+.0f}, range {g.min():+.0f} .. {g.max():+.0f}")
        for lo, hi in ((0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)):
            m = (per[:, 0] >= lo) & (per[:, 0] < hi)
            if m.sum() > 20:
                print(f"  velocity {int(lo*127):3d}-{int(hi*127):3d}: isolated notes {m.sum():5d}, attack peak after the MIDI onset: "
                      f"median {np.median(per[m, 1]):+.0f} ms (25-75%: {np.percentile(per[m,1],25):+.0f} .. {np.percentile(per[m,1],75):+.0f})")


if __name__ == "__main__":
    convert() if sys.argv[1] == "convert" else align()
