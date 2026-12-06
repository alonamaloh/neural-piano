"""Correct each recording year's hall-tail level from a hall comparison (analysis/hall_level.py --out ...).

    python3 analysis/correct_hall.py STAGE1_CKPT HALL_LEVEL.npz OUT_CKPT [--min-moments 10] [--shrink 8]

hall_level measures, per year and octave band (125 Hz - 8 kHz), ours - real in the drop from the note to the sound
0.15-0.45 s after a release (mostly the hall). That difference is the error of the tail's level, so room_logr
(log tail/dry power ratio at 12 log-frequency knots, per year and channel) is lowered by it: each knot takes the
value of the nearest band (in log frequency; knots below 125 Hz / above 8 kHz take the end bands), shrunk toward 0
by n/(n + shrink) for years with few moments, clipped to +-10 dB. Years with fewer than --min-moments are left alone.
Works on stage-1 format checkpoints (dict(config, ema, ...)).
"""
import math, sys
import numpy as np
import torch


def main():
    ck_in, hall, ck_out = sys.argv[1:4]
    mn = int(sys.argv[sys.argv.index("--min-moments") + 1]) if "--min-moments" in sys.argv else 10
    sh = float(sys.argv[sys.argv.index("--shrink") + 1]) if "--shrink" in sys.argv else 8.0
    h = np.load(hall)
    years, corr, bands = [str(y) for y in h["years"]], h["corr"], h["bands"]
    counts = h["counts"] if "counts" in h.files else np.full(len(years), 20)
    centers = np.sqrt(bands[:, 0] * bands[:, 1])
    knots = np.geomspace(40.0, 20000.0, 12)
    nearest = [int(np.argmin(np.abs(np.log(centers) - np.log(f)))) for f in knots]
    ck = torch.load(ck_in, map_location="cpu", weights_only=False)
    cfg_years = list(ck["config"]["years"])
    lr = ck["ema"]["room_logr"].clone()                                   # [ny, nc, 12]
    for y, c, n in zip(years, corr, counts):
        if y not in cfg_years or n < mn:
            print(f"{y}: left alone ({n} moments)"); continue
        d = np.clip(np.array([c[j] for j in nearest]) * n / (n + sh), -10, 10)     # dB, ours - real
        lr[cfg_years.index(y)] -= torch.tensor(d * math.log(10) / 10, dtype=lr.dtype)[None]
        print(f"{y}: tail level change by knot (dB): " + " ".join(f"{-v:+.1f}" for v in d) + f"   ({n} moments)")
    ck["ema"]["room_logr"] = lr
    ck["hall_correction"] = dict(source=hall)
    torch.save(ck, ck_out)
    print("wrote", ck_out)


if __name__ == "__main__":
    main()
