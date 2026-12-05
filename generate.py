"""Render audio from MIDI with a trained model, one sample at a time.

    python3 generate.py runs/first/best.pt --data data/maestro16k --file 3 \
        --start 10 --seconds 4 --out out.wav

Writes the generated audio and, next to it, the real recording of the same span
(<out>.real.wav). By default the state starts at zero, just like a real
virtual instrument would. --prime S first runs S seconds of the real
recording through the model (teacher forcing) to fill the state.
"""

import argparse
import time

import numpy as np
import soundfile as sf
import torch

from data import Corpus, collate
from midi_features import features_torch
from cond import MelCond
from logbank import N_BINS, PRE_ROLL, LogBank, spec_features
from model import PianoNet
from midi_features import N_FEATURES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--file", type=int, default=0, help="row number within the split")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--prime", type=float, default=0.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--out", default="out.wav")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location=args.device)
    net = PianoNet(**ck["config"]).to(args.device).eval()
    net.load_state_dict(ck.get("ema", ck["model"]))  # averaged weights when present
    sr = ck["config"]["sr"]

    corpus = Corpus(args.data, args.split, preload=False)
    n_cond = ck["config"].get("n_cond", N_FEATURES)
    if n_cond == N_BINS:
        corpus.pre = PRE_ROLL
    s0 = max(1, int((args.start - args.prime) * sr))
    n_prime = int(args.start * sr) - s0 if args.prime else 0
    n_gen = int(args.seconds * sr)
    b = collate([corpus.clip(args.file, s0, n_prime + n_gen)])
    ev = {k: v.to(args.device) for k, v in b["ev"].items()}
    if n_cond == N_FEATURES:
        midi = features_torch(ev, n_prime + n_gen, sr)
    elif n_cond == N_BINS:  # vocoder test: the real recording's log-bank spectrogram
        midi = spec_features(LogBank(sr).to(args.device), b["pre"].to(args.device),
                             b["target"].to(args.device))
    else:  # vocoder test: condition on the real recording's spectrogram
        midi = MelCond(sr).to(args.device)(b["target"].to(args.device))
    real = b["target"][0, n_prime:].numpy()

    states = net.initial_state(1, args.device)
    prev = torch.zeros(1, device=args.device)
    if n_prime:
        with torch.no_grad():
            _, states = net(b["prev"][:, :n_prime].to(args.device), midi[:, :n_prime], states)
        prev = b["prev"][:, n_prime].to(args.device)

    out = np.zeros(n_gen, np.float32)
    t0 = time.time()
    for t in range(n_gen):
        hidden, states = net.step(prev, midi[:, n_prime + t], states)
        prev = net.head.sample(hidden, args.temperature)
        out[t] = prev.item()
        if (t + 1) % sr == 0:
            print(f"{(t + 1) / sr:.0f}s generated ({(time.time() - t0) / ((t + 1) / sr):.1f}s per audio second)",
                  flush=True)
    sf.write(args.out, out, sr)
    sf.write(args.out.rsplit(".", 1)[0] + ".real.wav", real, sr)
    print(f"wrote {args.out}; rms generated {np.sqrt((out ** 2).mean()):.4f}, "
          f"real {np.sqrt((real ** 2).mean()):.4f}")


if __name__ == "__main__":
    main()
