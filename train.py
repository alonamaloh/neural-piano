"""Train PianoNet.

    python3 train.py --data data/maestro16k --out runs/first

Each clip is burn-in + train samples. The burn-in runs without gradients and
only fills the recurrent states (notes that started before the clip); the loss
is measured on the rest. Loss is reported in bits per sample.
"""

import argparse
import copy
import csv
import json
import math
import os
import time

import torch

from data import Corpus, fixed_batches, random_batches
from midi_features import features_torch
from cond import N_MELS, MelCond
from logbank import N_BINS, PRE_ROLL, LogBank, spec_features
from model import PianoNet

LN2 = math.log(2)


def to_device(batch, dev):
    move = lambda x: x.pin_memory().to(dev, non_blocking=True)
    out = dict(prev=move(batch["prev"]), target=move(batch["target"]),
               ev={k: move(v) for k, v in batch["ev"].items()})
    if "pre" in batch:
        out["pre"] = move(batch["pre"])
    return out


MEL = None   # set in main() when --cond mel
BANK = None  # set in main() when --cond spec


def clip_loss(net, batch, n_burn, sr, shuffle_midi=False, l2=False):
    """Mean NLL (nats/sample) over the non-burn-in part of each clip.
    shuffle_midi pairs every clip's audio with another clip's conditioning
    (MIDI or spectrogram)."""
    prev, target, ev = batch["prev"], batch["target"], batch["ev"]
    n_total = prev.shape[1]
    if BANK is not None:
        mel = spec_features(BANK, batch["pre"], target)
        if shuffle_midi:
            mel = mel.roll(1, dims=0)
        cond = lambda lo, hi: mel[:, lo:hi]
    elif MEL is not None:
        mel = MEL(target)
        if shuffle_midi:
            mel = mel.roll(1, dims=0)
        cond = lambda lo, hi: mel[:, lo:hi]
    else:
        if shuffle_midi:
            ev = {k: v.roll(1, dims=0) for k, v in ev.items()}
        cond = lambda lo, hi: features_torch(ev, hi - lo, sr, offset=lo)
    states = None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if n_burn:
            with torch.no_grad():
                _, states = net(prev[:, :n_burn], cond(0, n_burn))
        hidden, _ = net(prev[:, n_burn:], cond(n_burn, n_total), states)
        nll = net.head.nll(hidden, target[:, n_burn:]).mean()
        if l2:  # also return the expected squared coarse error
            return nll, net.head.coarse_sq_err(hidden, target[:, n_burn:]).mean()
        return nll


def evaluate(net, batches, n_burn, sr, dev):
    """Returns (loss, loss with mismatched MIDI), both in nats/sample."""
    net.eval()
    total, shuffled = 0.0, 0.0
    with torch.no_grad():
        for b in batches:
            b = to_device(b, dev)
            total += clip_loss(net, b, n_burn, sr).item()
            shuffled += clip_loss(net, b, n_burn, sr, shuffle_midi=True).item()
    net.train()
    return total / len(batches), shuffled / len(batches)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--burn", type=float, default=1.0, help="seconds of burn-in")
    ap.add_argument("--len", type=float, default=1.0, help="seconds with loss")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--sched-start", type=int, default=0,
                    help="step where the warmup + cosine schedule starts (to continue a finished run)")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=50.0)
    ap.add_argument("--pitch-lr-mult", type=float, default=0.01,
                    help="learning-rate multiplier for the resonators' log pitch")
    ap.add_argument("--head", choices=("dual", "mol"), default="dual")
    ap.add_argument("--C", type=int, default=128)
    ap.add_argument("--N", type=int, default=128)
    ap.add_argument("--H", type=int, default=384)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--res-per-key", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-clips", type=int, default=64)
    ap.add_argument("--cond", choices=("midi", "mel", "spec"), default="midi",
                    help="condition on the MIDI, or on the real audio's mel / log-bank spectrogram (vocoder test)")
    ap.add_argument("--stop-at", type=int, default=0,
                    help="stop after this step (keeps the --steps schedule; for comparisons)")
    ap.add_argument("--l2-weight", type=float, default=0.0,
                    help="weight of the expected squared coarse error (in coarse steps^2) added to the NLL")
    ap.add_argument("--rl-every", type=int, default=0,
                    help="RL step at most every this many steps (0 = no RL); needs --cond spec")
    ap.add_argument("--rl-weight", type=float, default=0.1)
    ap.add_argument("--rl-starts", type=int, default=4)
    ap.add_argument("--rl-group", type=int, default=8)
    ap.add_argument("--rl-prime", type=float, default=1.0, help="seconds of real audio before each episode")
    ap.add_argument("--rl-len", type=float, default=0.5, help="seconds of free-running audio per episode")
    ap.add_argument("--rl-gamma", type=float, default=0.9, help="discount per 5 ms frame")
    ap.add_argument("--rl-threads", type=int, default=16)
    ap.add_argument("--rl-kl", type=float, default=0.0,
                    help="KL penalty (per sample, nats) toward the starting model on the rollouts")
    ap.add_argument("--rl-kl-ref", choices=("start", "ema"), default="start",
                    help="KL toward the starting model, or toward the running average of the weights")
    ap.add_argument("--rl-adv", choices=("both", "positive"), default="both",
                    help="positive: learn only from better-than-group frames (self-imitation)")
    ap.add_argument("--init", help="checkpoint whose weights start a new run (fresh optimizer)")
    ap.add_argument("--ema", type=float, default=0.9995,
                    help="decay of the running average of the weights (0.9995 ~ last 2000 steps)")
    args = ap.parse_args()

    dev = "cuda"
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    train_set = Corpus(args.data, "train")
    val_set = Corpus(args.data, "validation")
    sr = train_set.sr
    n_burn, n_len = int(args.burn * sr), int(args.len * sr)
    config = dict(C=args.C, N=args.N, H=args.H, n_blocks=args.blocks, K=args.K, sr=sr,
                  resonators_per_key=args.res_per_key, head=args.head)
    if args.cond == "mel":
        global MEL
        MEL = MelCond(sr).to(dev)
        config["n_cond"] = N_MELS
    if args.cond == "spec":
        global BANK
        BANK = LogBank(sr).to(dev)
        config["n_cond"] = N_BINS
        train_set.pre = val_set.pre = PRE_ROLL

    net = PianoNet(**config, checkpoint=True).to(dev)
    named = list(net.named_parameters())
    pitch = [p for n, p in named if n.endswith("log_pitch")]
    decay = [p for n, p in named if p.ndim >= 2 and not n.endswith("log_pitch")]
    no_decay = [p for n, p in named if p.ndim < 2 and not n.endswith("log_pitch")]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=args.wd, lr_mult=1.0),
                             dict(params=no_decay, weight_decay=0.0, lr_mult=1.0),
                             dict(params=pitch, weight_decay=0.0, lr_mult=args.pitch_lr_mult)],
                            lr=args.lr, betas=(0.9, 0.95), fused=True)

    def lr_at(step):
        step -= args.sched_start
        total = args.steps - args.sched_start
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        p = (step - args.warmup) / max(1, total - args.warmup)
        return args.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))

    # Running average of the weights (EMA). Validation, best.pt and generation use it.
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    ema.checkpoint = False

    step, best = 0, float("inf")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        ema.load_state_dict(ck.get("ema", ck["model"]))
        step, best = ck["step"], ck["best"]
        if "ema" not in ck:
            best = float("inf")  # old best was not measured on averaged weights
        print(f"resumed at step {step}" + ("" if "ema" in ck else " (weight average starts now)"))
    elif args.init:
        ck = torch.load(args.init, map_location=dev)
        assert ck["config"] == config, f"--init config {ck['config']} != {config}"
        w = ck.get("ema", ck["model"])
        net.load_state_dict(w); ema.load_state_dict(w)
        print(f"started from the weights in {args.init} (step {ck['step']})")
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args) | dict(config=config), f, indent=1)
    print(f"params: {sum(p.numel() for p in net.parameters()):,}; sr {sr}; "
          f"clips {args.batch} x ({args.burn}s burn-in + {args.len}s loss)")

    val = fixed_batches(val_set, n_burn + n_len, args.val_clips, args.batch)
    batches = random_batches(train_set, n_burn + n_len, args.batch, seed=step)
    log = open(os.path.join(args.out, "log.csv"), "a", newline="")
    logw = csv.writer(log)

    def save(path):
        torch.save(dict(model=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                        step=step, best=best, config=config), path + ".tmp")
        os.replace(path + ".tmp", path)

    rl = None
    if args.rl_every:
        assert BANK is not None, "RL needs --cond spec"
        from rl import RLTrainer
        rl = RLTrainer(train_set, BANK, config, dev, starts=args.rl_starts, group=args.rl_group,
                       prime=args.rl_prime, length=args.rl_len, gamma=args.rl_gamma,
                       threads=args.rl_threads, seed=step, adv=args.rl_adv,
                       net=net, kl=args.rl_kl, ref=ema if args.rl_kl_ref == "ema" else None)
    rl_stats, last_rl = [], -10**9

    t0, run_loss, run_n, run_sq = time.time(), 0.0, 0, 0.0
    for batch in batches:
        if step >= args.steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step) * g["lr_mult"]
        if args.l2_weight:
            loss, sq = clip_loss(net, to_device(batch, dev), n_burn, sr, l2=True)
            run_sq += sq.item()
            total = loss + args.l2_weight * sq
        else:
            loss = total = clip_loss(net, to_device(batch, dev), n_burn, sr)
        opt.zero_grad(set_to_none=True)
        total.backward()
        if rl is not None and rl.ready() and step - last_rl >= args.rl_every:
            rl_loss, st = rl.loss(net)
            params = [p for p in net.parameters() if p.requires_grad]
            nll_norm = torch.norm(torch.stack([p.grad.norm() for p in params if p.grad is not None]))
            g_rl = torch.autograd.grad(args.rl_weight * rl_loss, params, allow_unused=True)
            st["gnorm_rl"] = torch.norm(torch.stack([g.norm() for g in g_rl if g is not None])).item()
            st["gnorm_nll"] = nll_norm.item()
            for p, g in zip(params, g_rl):
                if g is not None:
                    p.grad += g
            rl_stats.append(st)
            last_rl = step
        gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip).item()
        opt.step()
        if rl is not None and not rl.busy():
            rl.submit(net)
        step += 1
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - args.ema)
        run_loss += loss.item(); run_n += 1

        if step % args.log_every == 0:
            dt = time.time() - t0
            bits = run_loss / run_n / LN2
            sq_txt = f"  coarse sq err {run_sq / run_n:.3f}" if args.l2_weight else ""
            print(f"step {step:7d}  train {bits:.4f} bits/sample{sq_txt}  gnorm {gnorm:.2f}  "
                  f"lr {lr_at(step):.2e}  {args.log_every / dt:.2f} steps/s", flush=True)
            logw.writerow([step, "train", f"{bits:.5f}", f"{gnorm:.4f}", f"{lr_at(step):.3e}"])
            if rl_stats:
                m = {k: sum(d[k] for d in rl_stats) / len(rl_stats) for k in rl_stats[0]}
                print(f"step {step:7d}  RL x{len(rl_stats)}: rollout dB err {m['db_err']:.2f}  "
                      f"own-audio nll {m['nll_own']:.3f} bits  lp gap {m['lp_gap']:.3f}  "
                      f"KL {m['kl']:.4f}  rollout time {m['t_roll']:.1f}s  grad norm RL {m['gnorm_rl']:.2f} vs NLL {m['gnorm_nll']:.2f}",
                      flush=True)
                logw.writerow([step, "rl_db_err", f"{m['db_err']:.4f}", "", ""])
                logw.writerow([step, "rl_nll_own", f"{m['nll_own']:.4f}", "", ""])
                logw.writerow([step, "rl_gnorm", f"{m['gnorm_rl']:.4f}", f"{m['gnorm_nll']:.4f}", ""])
                logw.writerow([step, "rl_lp_gap", f"{m['lp_gap']:.4f}", "", ""])
                logw.writerow([step, "rl_kl", f"{m['kl']:.5f}", "", ""])
                rl_stats = []
            log.flush()
            t0, run_loss, run_n, run_sq = time.time(), 0.0, 0, 0.0

        if step % args.val_every == 0 or step == args.steps or step == args.stop_at:
            raw, _ = (x / LN2 for x in evaluate(net, val, n_burn, sr, dev))
            v, v_shuf = (x / LN2 for x in evaluate(ema, val, n_burn, sr, dev))
            ema.eval()
            print(f"step {step:7d}  VALIDATION {v:.4f} bits/sample (averaged; raw {raw:.4f})  "
                  f"{'MIDI' if MEL is None and BANK is None else 'spectrogram'} gain {v_shuf - v:.4f} bits/sample", flush=True)
            logw.writerow([step, "val", f"{v:.5f}", "", ""])
            logw.writerow([step, "val_raw", f"{raw:.5f}", "", ""])
            logw.writerow([step, "midi_gain", f"{v_shuf - v:.5f}", "", ""]); log.flush()
            if v < best:
                best = v
                save(os.path.join(args.out, "best.pt"))
            save(ckpt_path)
            t0 = time.time()
        if args.stop_at and step >= args.stop_at:
            break


if __name__ == "__main__":
    main()
