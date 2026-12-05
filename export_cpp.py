"""Export a trained PianoNet for the C++ engine (cpp/piano.cpp).

    python3 export_cpp.py runs/vocoder02_logbank/best.pt --out cpp/model.bin \
        --data data/maestro16k --file 0 --start 30 --seconds 3 --prime 1 \
        --job cpp/job.bin --check cpp/check.bin

model.bin  weights (averaged weights when the checkpoint has them), float32.
job.bin    conditioning for one stretch of a recording, plus the real audio
           to prime the state with (teacher forcing) -- what generate.py does.
check.bin  a few hundred teacher-forced steps run through PyTorch's
           net.step, with the hidden vectors and coarse logits it produced,
           so the C++ engine can be checked number by number.

All files are little-endian: int32 header fields, then float32 arrays.
"""

import argparse
import struct

import numpy as np
import torch

from data import Corpus, collate
from logbank import HOP, N_BINS, PRE_ROLL, LogBank, spec_features
from midi_features import N_FEATURES, features_torch
from model import PianoNet


def write_tensor(f, t):
    a = np.ascontiguousarray(t.detach().cpu().numpy(), dtype="<f4")
    f.write(struct.pack("<i", a.size))
    f.write(a.tobytes())


def export_model(net, cfg, path):
    export_state(net.state_dict(), cfg, path)


def export_state(sd, cfg, path):
    """Write weights from a PianoNet state dict (any device) in the C++ format."""
    assert cfg.get("head", "dual") == "dual", "C++ engine supports the dual softmax head only"
    C, N, H = cfg["C"], cfg["N"], cfg["H"]
    n_cond = cfg.get("n_cond", N_FEATURES)
    Hf = sd["head.fine_in.weight"].shape[0]
    with open(path, "wb") as f:
        f.write(b"PNO1")
        f.write(struct.pack("<7i", C, N, H, cfg["n_blocks"], n_cond, Hf, cfg["sr"]))
        write_tensor(f, sd["stem.weight"]); write_tensor(f, sd["stem.bias"])
        for i in range(cfg["n_blocks"]):
            p = f"blocks.{i}."
            theta = (sd[p + "theta_base"] * torch.exp(sd[p + "log_pitch"])).double()  # as PyTorch
            for name in ["norm1.weight", "in_proj.weight", "in_proj.bias",
                         "out_proj.weight", "out_proj.bias", "norm2.weight",
                         "mlp_in.weight", "mlp_in.bias", "mlp_out.weight", "mlp_out.bias"]:
                write_tensor(f, sd[p + name])
            write_tensor(f, torch.cos(theta)); write_tensor(f, torch.sin(theta))
        write_tensor(f, sd["norm_out.weight"])
        for name in ["coarse.weight", "coarse.bias", "fine_in.weight", "fine_in.bias",
                     "coarse_emb.weight", "fine_out.weight", "fine_out.bias"]:
            write_tensor(f, sd["head." + name])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", default="cpp/model.bin")
    ap.add_argument("--data", default="data/maestro16k")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--file", type=int, default=0)
    ap.add_argument("--start", type=float, default=30.0)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--prime", type=float, default=0.0)
    ap.add_argument("--job", help="also write a generation job here")
    ap.add_argument("--check", help="also write PyTorch reference steps here")
    ap.add_argument("--check-steps", type=int, default=400)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = ck["config"]
    net = PianoNet(**cfg).eval()
    net.load_state_dict(ck.get("ema", ck["model"]))
    export_model(net, cfg, args.out)
    print(f"wrote {args.out}")
    if not (args.job or args.check):
        return

    sr = cfg["sr"]
    n_cond = cfg.get("n_cond", N_FEATURES)
    corpus = Corpus(args.data, args.split, preload=False)
    if n_cond == N_BINS:
        corpus.pre = PRE_ROLL
    s0 = max(1, int((args.start - args.prime) * sr))
    n_prime = int(args.start * sr) - s0 if args.prime else 0
    n_gen = int(args.seconds * sr)
    n = n_prime + n_gen
    n = -(-n // HOP) * HOP
    b = collate([corpus.clip(args.file, s0, n)])
    if n_cond == N_BINS:
        cond = spec_features(LogBank(sr).cuda(), b["pre"].cuda(),
                             b["target"].cuda())[0].cpu()                  # [n, n_cond], scan needs CUDA
        frames, hop = cond[::HOP], HOP                                       # held per frame
        assert torch.equal(frames.repeat_interleave(HOP, 0)[:n], cond)
    elif n_cond == N_FEATURES:
        frames, hop = features_torch(b["ev"], n, sr)[0], 1
    else:
        raise SystemExit("export of mel conditioning not supported")
    prev = b["prev"][0]                                                      # prev[t] = x[t-1]

    if args.job:
        with open(args.job, "wb") as f:
            f.write(b"PJB1")
            f.write(struct.pack("<5i", hop, n_cond, frames.shape[0], n_prime, n_gen))
            write_tensor(f, frames)
            # prime inputs prev[0..n_prime-1], then the first input of generation
            first = prev[n_prime] if n_prime else torch.zeros(())
            write_tensor(f, torch.cat([prev[:n_prime], first.reshape(1)]))
        print(f"wrote {args.job}: {n_prime / sr:.2f}s prime + {n_gen / sr:.2f}s to generate, "
              f"hop {hop}, {frames.shape[0]} conditioning frames")

    if args.check:
        k = min(args.check_steps, n)
        states = net.initial_state(1, "cpu")
        hid, logits = [], []
        with torch.no_grad():
            for t in range(k):
                h, states = net.step(prev[t:t + 1], cond[t:t + 1] if n_cond == N_BINS
                                     else frames[t:t + 1], states)
                hid.append(h[0]); logits.append(net.head.coarse_logits(h)[0])
        with open(args.check, "wb") as f:
            f.write(b"PCK1")
            f.write(struct.pack("<i", k))
            write_tensor(f, prev[:k])
            write_tensor(f, (cond if n_cond == N_BINS else frames)[:k])
            write_tensor(f, torch.stack(hid)); write_tensor(f, torch.stack(logits))
        print(f"wrote {args.check}: {k} reference steps")


if __name__ == "__main__":
    main()
