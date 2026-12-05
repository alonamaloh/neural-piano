"""Cross-talk test: hold one melody note, strike bass notes under it, and
compare the melody pitch's level with the note played alone.

    python3 test_crosstalk.py STAGE1_CKPT VOCODER_CKPT [--year 2011]

Renders both with the C++ chain and prints the level at the melody's pitch over
time, and how much the bass notes change it. The melody (F#5) is not an
overtone of the bass notes (C3, G2), so a real piano would show almost no change.
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf
import torch
from scipy.signal import stft

from export_chain import export_stage1, export_voc, perf_events, write_events
from midi_features import Performance

MELODY, BASS = 57, (27, 22)     # keys: F#5; C3 and G2


def performance(with_bass):
    on = [np.zeros(0) for _ in range(88)]
    off = [np.zeros(0) for _ in range(88)]
    vel = [np.zeros(0, np.float32) for _ in range(88)]
    on[MELODY], off[MELODY], vel[MELODY] = np.array([0.5]), np.array([4.5]), np.array([0.6], np.float32)
    if with_bass:
        t = np.arange(1.0, 4.0, 0.5)
        for k, ts in ((BASS[0], t[::2]), (BASS[1], t[1::2])):
            on[k], off[k], vel[k] = ts, ts + 0.3, np.full(len(ts), 0.5, np.float32)
    return Performance(on, off, vel, [(np.array([0.0]), np.zeros(1, np.float32)) for _ in range(3)], 5.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage1")
    ap.add_argument("vocoder")
    ap.add_argument("--year", default="2011")
    ap.add_argument("--out", default="samples/crosstalk")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    root = os.path.dirname(os.path.abspath(__file__))
    levels = {}
    with tempfile.TemporaryDirectory() as d:
        export_stage1(torch.load(args.stage1, map_location="cpu", weights_only=False), f"{d}/s1.bin", year=args.year)
        export_voc(torch.load(args.vocoder, map_location="cpu", weights_only=False), f"{d}/voc.bin")
        for name, bass in (("alone", False), ("with_bass", True)):
            write_events(perf_events(performance(bass)), f"{d}/ev.bin")
            wav = os.path.join(args.out, f"{name}.wav")
            subprocess.run([os.path.join(root, "cpp", "chain16"), f"{d}/s1.bin", f"{d}/voc.bin", f"{d}/ev.bin", wav,
                            "--seconds", "5"], check=True, capture_output=True)
            y = sf.read(wav)[0]
            f, t, Z = stft(y, 16000, nperseg=2048, noverlap=2048 - 160)
            i = np.argmin(abs(f - 440 * 2 ** ((MELODY + 21 - 69) / 12)))
            levels[name] = 20 * np.log10(np.abs(Z[i - 1:i + 2]).max(0) + 1e-9)
    ref = levels["alone"][np.argmin(abs(t - 0.95))]
    sel = [np.argmin(abs(t - s)) for s in np.arange(0.9, 4.0, 0.1)]
    print("level at the melody pitch (dB), every 0.1 s from 0.9 s; bass strikes at 1.0, 1.5, ... 3.5 s")
    for name in levels:
        print(f"  {name:10s}", " ".join(f"{levels[name][j] - ref:+4.0f}" for j in sel))
    d = np.array([levels["with_bass"][j] - levels["alone"][j] for j in sel])
    print(f"  difference ", " ".join(f"{x:+4.0f}" for x in d))
    print(f"change caused by the bass notes: mean |.| {np.abs(d).mean():.1f} dB, largest {d[np.abs(d).argmax()]:+.1f} dB")


if __name__ == "__main__":
    main()
