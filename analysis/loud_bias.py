"""How far KeyNetOsc's frame loudness is from the real one, by how loud the real frame is.

    python3 analysis/loud_bias.py runs/s1_osc_02/ckpt_10000.pt [more checkpoints]

24 validation clips of 6 s (same clips for every checkpoint), first 1.5 s dropped; frame
energy = power summed over bins and channels. CPU.
"""
import os
import random, sys
import numpy as np
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import stage1

torch.set_num_threads(8)
stage1.use_data(f"{ROOT}/data/maestro48s")
from stage1 import SpecCorpus, collate, frame_features, build_stage1, DB_PER_UNIT

val = SpecCorpus(f"{ROOT}/data/maestro48s", "validation")
n, burn = 3000, 750
rng = random.Random(7)
clips = [val.random_clip(rng, n) for _ in range(24)]
for path in sys.argv[1:]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = build_stage1(ck["config"], checkpoint=False).eval(); net.load_state_dict(ck["ema"], strict=False)
    P, R, err = [], [], []
    with torch.no_grad():
        for i in range(0, 24, 4):
            b = collate(clips[i:i + 4])
            p, _ = net(frame_features(b["ev"], n, "cpu"), None, b["year"])
            err.append((p[:, burn:] - b["spec"][:, burn:]).abs().mean().item() * DB_PER_UNIT)
            tot = lambda x: torch.log(torch.exp(3 * x[:, burn:]).sum((-1, -2))) / 3 * DB_PER_UNIT
            P.append(tot(p).flatten()); R.append(tot(b["spec"]).flatten())
    P, R = torch.cat(P).numpy(), torch.cat(R).numpy()
    d = P - R
    q = np.percentile(R, [0, 25, 50, 75, 90, 97, 100])
    row = []
    for lo, hi in zip(q[:-1], q[1:]):
        m = (R >= lo) & (R <= hi)
        row.append(np.median(d[m]))
    print(f"{path}: frame error {np.mean(err):.3f} dB | predicted minus real by loudness "
          f"(0-25/25-50/50-75/75-90/90-97/97-100%): " + " ".join(f"{x:+.1f}" for x in row), flush=True)
