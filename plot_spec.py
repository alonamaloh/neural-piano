"""Filter-bank spectrograms of real vs generated audio, one panel each.

    python3 plot_spec.py out.png real.wav gen1.wav [gen2.wav ...] --titles ... --prime-from FILE START
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from matplotlib.colors import LinearSegmentedColormap

from data import Corpus
from logbank import HOP, LogBank

BLUES = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("wavs", nargs="+")
    ap.add_argument("--titles", nargs="+")
    ap.add_argument("--data", default="data/maestro16k")
    ap.add_argument("--file", type=int, default=0)
    ap.add_argument("--start", type=float, required=True, help="where the clips start in the recording (s)")
    ap.add_argument("--range-db", type=float, default=70)
    args = ap.parse_args()

    sr = 16000
    # Warm the filters up on the real second of audio before the clip (the
    # generated clips were primed with exactly that audio).
    audio = Corpus(args.data, "validation", preload=False).audio(args.file)
    s0 = int(args.start * sr)
    pre = audio[s0 - sr:s0].astype(np.float32) / 32768
    bank = LogBank(sr).cuda()
    specs = []
    for w in args.wavs:
        x = sf.read(w)[0].astype(np.float32)
        full = np.concatenate([pre, x])
        full = full[: len(full) // HOP * HOP]
        with torch.no_grad():
            L = bank.frames(torch.from_numpy(full).cuda()[None])[0].cpu().numpy()[sr // HOP:]
        specs.append(10 * L / np.log(10))                       # dB re full-scale power
    top = max(s.max() for s in specs)
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    fig, axes = plt.subplots(len(specs), 1, figsize=(10, 2.6 * len(specs)), sharex=True,
                             constrained_layout=True)
    for ax, s, title in zip(np.atleast_1d(axes), specs, args.titles or args.wavs):
        t = np.arange(s.shape[0]) * HOP / sr
        im = ax.imshow(s.T, origin="lower", aspect="auto", cmap=cmap,
                       vmin=top - args.range_db, vmax=top,
                       extent=[0, t[-1] + HOP / sr, -0.5, s.shape[1] - 0.5])
        ax.set_title(title, loc="left", fontsize=11, color="#222222")
        ticks = [24 * o for o in range(9) if 24 * o < s.shape[1]]
        ax.set_yticks(ticks, [f"A{o}" for o in range(len(ticks))], fontsize=9, color="#555555")
        ax.set_ylabel("pitch", fontsize=9, color="#555555")
        ax.tick_params(colors="#555555", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#bbbbbb")
    np.atleast_1d(axes)[-1].set_xlabel("time (s)", fontsize=9, color="#555555")
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01)
    cb.set_label("power (dB)", fontsize=9, color="#555555")
    cb.ax.tick_params(labelsize=8, colors="#555555")
    fig.savefig(args.out, dpi=110, facecolor="white")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
