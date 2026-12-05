"""Would a vector per RECORDING beat the vector per year? Test on a frozen KeyNet.

For validation recordings (two per year), start from the year's 16-number vector
and fit, on the FIRST half of the recording only:
  vec       the 16 numbers
  vec+eq    the 16 numbers and the 196-bin tone curve
All other weights stay frozen. Score on fixed clips from the SECOND half.
Then the Liszt half-pedal passage (file 20, 2.6 -> 3.2 s), fitted only on 10 s onward.
"""
import argparse
import random

import numpy as np
import torch

from precompute_spec import dequantize
from stage1 import DB_PER_UNIT, SpecCorpus, build_stage1, collate, predict_frames, spec_loss

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--per-year", type=int, default=2)
ap.add_argument("--lr", type=float, default=0.02)
args = ap.parse_args()
N, BURN, dev = 800, 200, "cuda"          # 4 s clips, loss on the last 3 s

ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
net = build_stage1(ck["config"]).to(dev)
net.load_state_dict(ck["ema"])
net.requires_grad_(False)
base = {k: v.clone() for k, v in net.state_dict().items()}
val = SpecCorpus("data/maestro16k", "validation")
print("checkpoint step", ck["step"], flush=True)


def fit(i, lo, hi, eq, seed=0):
    """Fit recording i's vector (and tone curve) on frames lo..hi; leaves net fitted."""
    net.load_state_dict(base)
    params = [net.year_in.weight] + ([net.eq.weight] if eq else [])
    for p in (net.year_in.weight, net.eq.weight):
        p.requires_grad_(any(p is q for q in params))
    opt = torch.optim.Adam(params, lr=args.lr)     # only this recording's year row gets a gradient
    rng = random.Random(seed)
    for s in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = args.lr * (1 - s / args.steps)
        b = collate([val.clip(i, rng.randrange(lo, hi - N), N) for _ in range(args.batch)])
        loss = spec_loss(net, b, BURN, dev, w_energy=1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()


@torch.no_grad()
def score(batches):
    r = [[x.item() for x in spec_loss(net, b, BURN, dev, parts=True)] for b in batches]
    return np.mean(r, 0) * DB_PER_UNIT


picks, seen = [], {}
for i, y in enumerate(val.year):
    if seen.get(y, 0) < args.per_year and val.n_frames[i] > 8 * N:
        seen[y] = seen.get(y, 0) + 1
        picks.append(i)
res = []
for i in picks:
    n = int(val.n_frames[i]); half = n // 2
    rng = random.Random(999)
    test = [collate([val.clip(i, rng.randrange(half, n - N), N) for _ in range(args.batch)]) for _ in range(4)]
    net.load_state_dict(base); row = [score(test)]
    for eq in (False, True):
        fit(i, 0, half, eq)
        row.append(score(test))
    res.append(row)
    print(f"file {i:3d} ({val.year[i]}): held-out spectrogram err  year {row[0][0]:.2f}  vec {row[1][0]:.2f}  "
          f"vec+eq {row[2][0]:.2f} dB | band energy err {row[0][1]:.2f} {row[1][1]:.2f} {row[2][1]:.2f}", flush=True)
res = np.array(res)                                   # [recordings, variants, (bin, energy)]
for m, name in enumerate(("spectrogram err", "band energy err")):
    print(f"== {name} on the held-out halves, {len(res)} recordings: year {res[:, 0, m].mean():.3f} dB")
    for v, label in ((1, "vec"), (2, "vec+eq")):
        d = res[:, v, m] - res[:, 0, m]
        print(f"   {label:7s} {res[:, v, m].mean():.3f}  change {d.mean():+.3f} +- {d.std(ddof=1) / np.sqrt(len(d)):.3f}, "
              f"better on {(d < 0).sum()}/{len(d)}")

lev = lambda x: 10 * np.log10(np.exp(3.0 * x.astype(np.float64)).sum(-1))
change = lambda x: lev(x)[640] - lev(x)[520]
print(f"== Liszt, 2.6 -> 3.2 s (fitted on 10 s onward): real {change(dequantize(np.asarray(val.spec[20][:1000]))):+.1f} dB")
for label, eq in (("year", None), ("vec", False), ("vec+eq", True)):
    net.load_state_dict(base)
    if eq is not None:
        fit(20, 2000, int(val.n_frames[20]), eq)
    net.eval()
    p = predict_frames(net, val.perf[20], 0, 1000, year=val.year[20])[0].float().cpu().numpy()
    net.train()
    print(f"   {label:7s} {change(p):+.1f} dB")
print("done", flush=True)
