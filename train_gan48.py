"""Train the 48 kHz stereo vocoder (gan48.py) on real stereo filter-bank frames.

    python3 train_gan48.py --data data/maestro48s --out runs/v48_01 --init16 runs/gan05/ckpt.pt

Each clip: 1 s of pre-roll (filter-bank warm-up), --burn seconds without
gradient (fills the recurrent states), then --len seconds with losses.
For the first --disc-start steps only the spectral losses are used.

Every --val-every steps (averaged weights): log-amplitude L1 on fixed
validation clips, and the 4 fixed clips (validation files 0, 20, 60, 100,
3 s from 30 s) saved as 48 kHz stereo wav and scored: filter-bank corr / dB
error (per channel), hiss (3-8 kHz) and air (8-20 kHz) vs. real, and stereo
width (S/M power ratio) vs. real.
"""

import argparse
import copy
import csv
import json
import os
import random
import time

import numpy as np
import soundfile as sf
import torch
from scipy.signal import welch

from compare import corr
from data48 import Corpus48, batches
from gan import d_loss, fm_loss, g_adv_loss
from gan48 import (HOP, SR, SUB_HOP, Discriminators48, Vocoder48, bank48, lrms, norm_frames48,
                   stereo_losses)

EVAL_FILES, EVAL_START, EVAL_SECONDS, EVAL_BURN = [0, 20, 60, 100], 30, 3, 2


def run_clip(G, bank, audio, n_burn, grad=True, noise_seed=None, chunk=4):
    """audio [B, 2, PRE + n_burn + n] -> (generated, real, generated burn-in), [B, 2, *]."""
    pre = bank.pre_roll
    fr = norm_frames48(bank, audio, chunk)[:, pre // HOP:]
    kb = n_burn // HOP
    gen = torch.Generator(device="cuda").manual_seed(noise_seed) if noise_seed is not None else None
    B, nF = fr.shape[:2]
    noise = torch.randn(B, nF * SUB_HOP, G.n_noise, device="cuda", generator=gen)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            sb, st = G(fr[:, :kb], noise[:, :kb * SUB_HOP])
        with torch.set_grad_enabled(grad):
            sm, _ = G(fr[:, kb:], noise[:, kb * SUB_HOP:], st)
    y = G.synth(torch.cat([sb, sm], -1))          # synthesize across the seam
    return y[..., n_burn:], audio[..., pre + n_burn:], y[..., :n_burn].detach()


def level_db(x, lo, hi):
    f, p = welch(x, SR, nperseg=4096)
    m = (f >= lo) & (f < hi)
    return 10 * np.log10(p[m].sum() + 1e-20)


@torch.no_grad()
def free_eval(G, bank, val_set, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    m = {k: [] for k in ("corr", "db_err", "hiss", "air", "width")}
    pre = bank.pre_roll
    for f in EVAL_FILES:
        s0 = (EVAL_START - EVAL_BURN) * SR
        x = torch.from_numpy(val_set.clip(f, s0, (EVAL_BURN + EVAL_SECONDS) * SR, pre)).cuda()[None]
        y, real, _ = run_clip(G, bank, x, EVAL_BURN * SR, grad=False, noise_seed=f, chunk=1)
        y = y.clamp(-1, 1)
        sf.write(os.path.join(out_dir, f"gen_f{f}.wav"), y[0].T.cpu().numpy(), SR)
        warm = x[..., pre + EVAL_BURN * SR - SR:pre + EVAL_BURN * SR]          # real second before
        R = norm_frames48(bank, torch.cat([warm, real], -1), 1)[0, SR // HOP:].cpu().numpy()
        Gf = norm_frames48(bank, torch.cat([warm, y], -1), 1)[0, SR // HOP:].cpu().numpy()
        m["corr"].append(np.mean([corr(Gf[:, c], R[:, c]) for c in range(2)]))
        m["db_err"].append(np.abs(Gf - R).mean() * 3.0 * 10 / np.log(10))     # frames are (log p + 16) / 3
        g, r = y[0].cpu().numpy(), real[0].cpu().numpy()
        m["hiss"].append(np.mean([level_db(g[c], 3000, 8000) - level_db(r[c], 3000, 8000) for c in range(2)]))
        m["air"].append(np.mean([level_db(g[c], 8000, 20000) - level_db(r[c], 8000, 20000) for c in range(2)]))
        sm = lambda a: 10 * np.log10(((a[0] - a[1]) ** 2).mean() / ((a[0] + a[1]) ** 2).mean())
        m["width"].append(sm(g) - sm(r))
    return {k: float(np.mean(v)) for k, v in m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/maestro48s")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init16", help="16 kHz vocoder checkpoint to warm-start the sample-rate part from")
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--stop-at", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--burn", type=float, default=1.0)
    ap.add_argument("--len", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-d", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--disc-start", type=int, default=2000)
    ap.add_argument("--w-stft", type=float, default=45.0)
    ap.add_argument("--w-fm", type=float, default=2.0)
    ap.add_argument("--w-bank", type=float, default=20.0)
    ap.add_argument("--w-band", type=float, default=10.0)
    ap.add_argument("--w-low", type=float, default=10.0)
    ap.add_argument("--pitch-lr-mult", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=100.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-clips", type=int, default=16)
    ap.add_argument("--Cf", type=int, default=128)
    ap.add_argument("--nf", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    train_set, val_set = Corpus48(args.data, "train"), Corpus48(args.data, "validation")
    bank = bank48().cuda()
    pre = bank.pre_roll
    n_burn, n_len = int(args.burn * SR), int(args.len * SR)
    assert n_burn % HOP == 0 and n_len % HOP == 0
    config = dict(Cf=args.Cf, Nf=args.Cf, Hf=3 * args.Cf, nf=args.nf)

    G = Vocoder48(**config).cuda()
    D = Discriminators48().cuda()
    named = list(G.named_parameters())
    pitch = [p for n, p in named if n.endswith("log_pitch")]
    rest = [p for n, p in named if not n.endswith("log_pitch")]
    opt_g = torch.optim.AdamW([dict(params=rest, lr_mult=1.0),
                               dict(params=pitch, lr_mult=args.pitch_lr_mult, weight_decay=0.0)],
                              lr=args.lr, betas=(0.8, 0.99), weight_decay=0.0)
    opt_d = torch.optim.AdamW(D.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=0.0)

    step = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cuda")
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        step = ck["step"]
        ema = copy.deepcopy(G).eval().requires_grad_(False)
        ema.load_state_dict(ck["ema"])
        print(f"resumed at step {step}")
    else:
        if args.init16:
            n = G.from_vocoder16(torch.load(args.init16, map_location="cuda")["ema"])
            print(f"warm start from {args.init16}: {n} tensors copied")
        ema = copy.deepcopy(G).eval().requires_grad_(False)
    ema.checkpoint = False
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args) | dict(config=config), f, indent=1)
    print(f"generator params {sum(p.numel() for p in G.parameters()):,}, "
          f"judge params {sum(p.numel() for p in D.parameters()):,}", flush=True)

    def save():
        torch.save(dict(G=G.state_dict(), D=D.state_dict(), ema=ema.state_dict(),
                        opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict(),
                        step=step, config=config), ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    rng = random.Random(1234)
    val = []
    for _ in range(args.val_clips):
        i, s = val_set.random_pos(rng, n_burn + n_len)
        val.append(val_set.clip(i, s, n_burn + n_len, pre))
    val = [torch.from_numpy(np.stack(val[j:j + args.batch])) for j in range(0, len(val), args.batch)]
    log = open(os.path.join(args.out, "log.csv"), "a", newline="")
    logw = csv.writer(log)
    eval_csv = os.path.join(args.out, "free_eval.csv")
    W = dict(stft=args.w_stft, bank=args.w_bank, band=args.w_band, low=args.w_low)

    acc, t0 = {}, time.time()
    for audio in batches(train_set, n_burn + n_len, pre, args.batch, seed=step):
        if step >= args.steps or (args.stop_at and step >= args.stop_at):
            break
        lr_scale = min(1.0, (step + 1) / args.warmup)
        for g in opt_g.param_groups:
            g["lr"] = args.lr * lr_scale * g["lr_mult"]
        adv_on = step >= args.disc_start

        y, x, y_burn = run_clip(G, bank, audio, n_burn)
        st = {}
        if adv_on:
            xd, yd = x.flatten(0, 1), y.flatten(0, 1)            # L and R as separate clips
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ld = d_loss(D(xd), D(yd.detach()))
            opt_d.zero_grad(set_to_none=True)
            ld.backward()
            opt_d.step()
            st["d"] = ld.item()

        warm_real = audio[..., :pre + n_burn]
        warm_gen = torch.cat([audio[..., :pre], y_burn], -1)
        L = stereo_losses(bank, y, x, warm_gen, warm_real, args.w_band > 0, args.w_low > 0)
        lg = W["stft"] * (L["l1"] + L["sc"]) + W["bank"] * L["bank"]
        lg = lg + W["band"] * L.get("band", 0.0) + W["low"] * L.get("low", 0.0)
        if adv_on:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                real_out, fake_out = D(xd), D(yd)
                adv, fm = g_adv_loss(fake_out), fm_loss(real_out, fake_out)
            lg = lg + adv + args.w_fm * fm
            st["adv"], st["fm"] = adv.item(), fm.item()
        opt_g.zero_grad(set_to_none=True)
        lg.backward()
        st["gnorm"] = torch.nn.utils.clip_grad_norm_(G.parameters(), args.clip).item()
        opt_g.step()
        step += 1
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(G.parameters()), 1 - args.ema)
        for k, v in L.items():
            st[k if k in ("l1", "sc") else k + "_db"] = v.item() * (1 if k in ("l1", "sc") else 10 / 2.302585)
        for k, v in st.items():
            acc.setdefault(k, []).append(v)

        if step % args.log_every == 0:
            m = {k: sum(v) / len(v) for k, v in acc.items()}
            dt = time.time() - t0
            print(f"step {step:7d}  " + "  ".join(f"{k} {v:.4f}" for k, v in m.items())
                  + f"  {args.log_every / dt:.2f} steps/s  {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                  flush=True)
            for k, v in m.items():
                logw.writerow([step, k, f"{v:.5f}"])
            log.flush()
            acc, t0 = {}, time.time()

        if step % args.val_every == 0:
            with torch.no_grad():
                vl = []
                for i, a in enumerate(val):
                    yv, xv, _ = run_clip(ema, bank, a.cuda(), n_burn, grad=False, noise_seed=i)
                    from gan import stft_loss
                    from gan48 import STFT_SIZES48
                    vl.append(stft_loss(lrms(yv), lrms(xv), STFT_SIZES48)[0].item())
            r = free_eval(ema, bank, val_set, os.path.join(args.out, "samples", f"s{step}"))
            print(f"step {step:7d}  VALIDATION log-amp L1 {np.mean(vl):.4f}  free: corr {r['corr']:+.3f}  "
                  f"dB err {r['db_err']:.2f}  hiss {r['hiss']:+.1f} dB  air {r['air']:+.1f} dB  "
                  f"width {r['width']:+.1f} dB", flush=True)
            logw.writerow([step, "val_l1", f"{np.mean(vl):.5f}"]); log.flush()
            new = not os.path.exists(eval_csv)
            with open(eval_csv, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["step"] + list(r))
                if new:
                    w.writeheader()
                w.writerow(dict(step=step, **r))
            save()
            t0 = time.time()
    save()


if __name__ == "__main__":
    main()
