"""How well does generated audio follow the real recording? Phase is ignored.

    python3 compare.py gen.wav real.wav [--baseline other.wav]

Two measures, both on log power with each frequency's mean over the clip
removed (so only *when* each frequency rises and falls counts, not overall
tone color), then the correlation between the two (1 = perfect, 0 = none):

  stft     64 ms windows, linear frequency bins
  logbank  our constant-Q filter bank (logbank.py), the vocoder's own input

The first --skip seconds are left out of the filter-bank measure: its lowest
bins are still warming up from silence there. Also prints the mean absolute
difference in dB between the two filter-bank spectrograms (no mean removed).
--baseline gives another stretch of real audio for comparison: real music that
is NOT the same moment.
"""

import argparse

import numpy as np
import soundfile as sf
import torch
from scipy.signal import stft

from logbank import HOP, LogBank


def corr(x, y):
    x = x - x.mean(0, keepdims=True)
    y = y - y.mean(0, keepdims=True)
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def stft_logpow(x, sr):
    _, _, Z = stft(x, sr, nperseg=1024)
    return np.log(np.abs(Z) ** 2 + 1e-10).T          # [frames, freqs]


def bank_logpow(bank, x, dev):
    x = x[: len(x) // HOP * HOP]
    with torch.no_grad():
        return bank.frames(torch.from_numpy(x.astype(np.float32)).to(dev)[None])[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gen", nargs="+")
    ap.add_argument("--real", required=True)
    ap.add_argument("--baseline")
    ap.add_argument("--skip", type=float, default=1.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    real, sr = sf.read(args.real)
    bank = LogBank(sr).to(args.device)
    k0 = int(args.skip * sr / HOP)
    r_stft, r_bank = stft_logpow(real, sr), bank_logpow(bank, real, args.device)[k0:]
    others = [(g, sf.read(g)[0]) for g in args.gen]
    if args.baseline:
        others.append(("baseline: " + args.baseline, sf.read(args.baseline)[0]))
    print(f"{'':60s} {'stft':>7s} {'logbank':>8s} {'|dB diff|':>10s}")
    for name, x in others:
        n = min(len(x), len(real))
        g_stft = stft_logpow(x[:n], sr)
        g_bank = bank_logpow(bank, x[:n], args.device)[k0:]
        m = min(len(g_bank), len(r_bank))
        db = np.abs(g_bank[:m] - r_bank[:m]).mean() * 10 / np.log(10)
        print(f"{name[-60:]:60s} {corr(g_stft, r_stft[:len(g_stft)]):+7.3f} "
              f"{corr(g_bank[:m], r_bank[:m]):+8.3f} {db:10.1f}")


if __name__ == "__main__":
    main()
