"""Measure RL rollout statistics of a checkpoint, without training.

    python3 rl_probe.py runs/vocoder04_gentle/ckpt.pt [more ckpts...] --batches 16

Uses the same rollouts and reward as rl.py, on a FIXED set of validation clips
(same clips and seeds for every checkpoint), so the numbers are comparable
across runs and steps:

  db_err   mean |dB difference| between generated and real filter-bank frames
  nll_own  mean -log2 p of the samples the model drew (how random its output is)
"""

import argparse
import math
import random

import numpy as np
import torch

from data import Corpus
from export_cpp import export_state
from logbank import LogBank, PRE_ROLL
from rl import RLTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--data", default="data/maestro16k")
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    dev = "cuda"
    corpus = Corpus(args.data, "validation", preload=False)
    corpus.pre = PRE_ROLL
    bank = LogBank(16000).to(dev)
    first = None
    for path in args.ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck.get("ema", ck["model"])
        rl = RLTrainer(corpus, bank, ck["config"], dev, threads=args.threads)
        rl.rng = random.Random(4242)                  # same clips for every checkpoint
        export_state(sd, ck["config"], rl.path)
        rl.engine.load(rl.path)
        errs, nlls = [], []
        for i in range(args.batches):
            from data import collate
            from logbank import HOP, spec_features
            n = rl.n_prime + rl.n_gen
            b = collate([corpus.random_clip(rl.rng, n) for _ in range(rl.S)])
            pre, prev, target = (b[k].to(dev) for k in ("pre", "prev", "target"))
            cond = spec_features(bank, pre, target)
            job = dict(pre=pre, prev=prev, target=target)
            u, lp = rl.engine.rollouts(cond[:, ::HOP].float().cpu().numpy(),
                                       prev[:, :rl.n_prime + 1].float().cpu().numpy(),
                                       rl.G, rl.n_gen, HOP, seed=1000 + i, threads=args.threads)
            gen = (torch.from_numpy(u).to(dev).float() - 32768) / 32768
            r = rl._rewards(job, gen.view(rl.S * rl.G, rl.n_gen))
            errs.append(-r.mean().item())
            nlls.append(-lp.mean() / math.log(2))
        errs, nlls = np.array(errs), np.array(nlls)
        line = (f"{path} (step {ck['step']}): rollout dB err {errs.mean():.3f}"
                f"   own-audio nll {nlls.mean():.3f} bits")
        if first is None:
            first = (errs, nlls)
        else:  # paired: same clips and seeds as the first checkpoint
            de, dn = errs - first[0], nlls - first[1]
            se = lambda d: d.std(ddof=1) / np.sqrt(len(d))
            line += (f"   vs first: dB err {de.mean():+.3f} ± {se(de):.3f}, "
                     f"nll {dn.mean():+.3f} ± {se(dn):.3f}")
        print(line, flush=True)


if __name__ == "__main__":
    main()
