"""Train the direct vocoder (gan.py): filter-bank frames -> audio.

    python3 train_gan.py --data data/maestro16k --out runs/gan01

Each clip: PRE_ROLL samples to warm up the filter bank, then burn-in (no
gradient, fills the generator's recurrent states), then the part with losses.
For the first --disc-start steps only the spectral loss is used.

Every --val-every steps (with the averaged generator weights):
  - spectral loss on fixed validation clips
  - the 4 fixed clips of eval_free.py (validation files 0, 20, 60, 100, 3 s
    starting at 30 s), saved as wav, and scored the same way (free_eval.csv)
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
from data import Corpus, collate
from gan import Discriminators, Vocoder, band_loss, d_loss, fm_loss, g_adv_loss, low_band_loss, stft_loss
from logbank import HOP, NORM_MEAN, NORM_STD, PRE_ROLL, LogBank, bank_loss

SR = 16000
EVAL_FILES, EVAL_START, EVAL_SECONDS, EVAL_BURN = [0, 20, 60, 100], 30, 3, 2


def norm_frames(bank, audio):
    return (bank.frames(audio) - NORM_MEAN) / NORM_STD


def batch_iter(corpus, n, B, seed):
    rng = random.Random(seed)
    while True:
        b = collate([corpus.random_clip(rng, n) for _ in range(B)])
        yield torch.cat([b["pre"], b["target"]], 1).pin_memory().cuda(non_blocking=True)


def stage1_batch_iter(corpus, n, B, seed, ctx):
    """Like batch_iter, plus the MIDI events of each clip from ctx samples before it
    (stage 1 needs context), for stage1_frames."""
    from midi_features import clip_events, collate_events
    from stage1 import YEAR_OF, YEARS
    rng = random.Random(seed)
    ok = corpus.lengths > n + 1
    weights = np.where(ok, corpus.lengths - n - 1, 0)
    while True:
        items, evs, years = [], [], []
        for _ in range(B):
            i = rng.choices(range(len(corpus.rows)), weights)[0]
            start = rng.randrange(1, corpus.lengths[i] - n)
            items.append(corpus.clip(i, start, n))
            evs.append(clip_events(corpus.perf(i), (start - ctx) / SR, (start + n + HOP) / SR))
            years.append(YEARS.index(YEAR_OF[corpus.rows[i]["id"]]))
        b = collate(items)
        ev = {k: torch.from_numpy(v).cuda(non_blocking=True) for k, v in collate_events(evs).items()}
        ev["year"] = torch.tensor(years, device="cuda")
        yield torch.cat([b["pre"], b["target"]], 1).pin_memory().cuda(non_blocking=True), ev


@torch.no_grad()
def stage1_frames(S1, ev, n_frames, ctx_frames):
    """Stage-1 prediction for the n_frames after ctx_frames of MIDI context."""
    from stage1 import frame_features
    year = ev.pop("year", None) if S1.years else None
    feats = frame_features({k: v for k, v in ev.items() if k != "year"}, ctx_frames + n_frames, "cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p, _ = S1(feats, None, year)
    return p[:, ctx_frames:].float()


def run_clip(G, bank, audio, n_burn, grad=True, noise_seed=None, with_burn=False, frames=None):
    """audio [B, PRE + n_burn + n] -> (generated, real) for the last n samples.
    frames: the vocoder's input for the n_burn + n samples (default: the real
    audio's filter-bank frames)."""
    fr = norm_frames(bank, audio)[:, PRE_ROLL // HOP:] if frames is None else frames
    kb = n_burn // HOP
    gen = None
    if noise_seed is not None:
        gen = torch.Generator(device="cuda").manual_seed(noise_seed)
    B, nF = fr.shape[:2]
    noise = torch.randn(B, nF * HOP, G.n_noise, device="cuda", generator=gen)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            y_burn, st = G(fr[:, :kb], noise[:, :n_burn])
        with torch.set_grad_enabled(grad):
            y, _ = G(fr[:, kb:], noise[:, n_burn:], st)
    if with_burn:
        return y, audio[:, PRE_ROLL + n_burn:], y_burn
    return y, audio[:, PRE_ROLL + n_burn:]


def rms_windows(x, n=8000):
    return np.array([np.sqrt((x[i:i + n] ** 2).mean()) for i in range(0, len(x) - n + 1, n)])


@torch.no_grad()
def free_eval(G, bank, val_set, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    m = {"corr": [], "db_err": [], "burst": [], "hiss": []}
    for f in EVAL_FILES:
        a = val_set.audio(f)
        s0 = (EVAL_START - EVAL_BURN) * SR - PRE_ROLL
        x = torch.from_numpy(a[s0:(EVAL_START + EVAL_SECONDS) * SR].astype(np.float32) / 32768).cuda()[None]
        y, real = run_clip(G, bank, x, EVAL_BURN * SR, grad=False, noise_seed=f)
        y = y.clamp(-1, 1)
        sf.write(os.path.join(out_dir, f"gen_f{f}.wav"), y[0].cpu().numpy(), SR)
        # filter bank warmed up on the real second before the clip
        pre = x[:, PRE_ROLL + EVAL_BURN * SR - SR:PRE_ROLL + EVAL_BURN * SR]
        R = bank.frames(torch.cat([pre, real], 1))[0, SR // HOP:].cpu().numpy()
        Gf = bank.frames(torch.cat([pre, y], 1))[0, SR // HOP:].cpu().numpy()
        m["corr"].append(corr(Gf, R))
        m["db_err"].append(np.abs(Gf - R).mean() * 10 / np.log(10))
        g, r = y[0].cpu().numpy(), real[0].cpu().numpy()
        m["burst"].append(rms_windows(g).max() / max(rms_windows(r).max(), 1e-6))
        fr_, pr = welch(r, SR, nperseg=2048)
        _, pg = welch(g, SR, nperseg=2048)
        band = (fr_ >= 3000) & (fr_ < 8000)
        m["hiss"].append(10 * np.log10(pg[band].sum() / max(pr[band].sum(), 1e-20)))
    return {k: float(np.mean(v)) for k, v in m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=400_000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--burn", type=float, default=1.0)
    ap.add_argument("--len", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-d", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--disc-start", type=int, default=2000)
    ap.add_argument("--w-stft", type=float, default=45.0)
    ap.add_argument("--w-fm", type=float, default=2.0)
    ap.add_argument("--w-bank", type=float, default=20.0,
                    help="weight of the log filter-bank loss (nats of log power)")
    ap.add_argument("--w-band", type=float, default=0.0,
                    help="weight of the band-envelope loss (log power, 1/3 octave, 8 ms frames)")
    ap.add_argument("--w-low", type=float, default=0.0,
                    help="weight of the bass band-energy loss (31-250 Hz)")
    ap.add_argument("--stage1", help="stage-1 checkpoint: train the vocoder on its predicted "
                    "frames (target: the real audio) -- fine-tuning for the whole chain")
    ap.add_argument("--p-real", type=float, default=0.25,
                    help="with --stage1, fraction of batches that still use the real frames")
    ap.add_argument("--s1-context", type=float, default=4.0, help="seconds of MIDI context for stage 1")
    ap.add_argument("--init", help="checkpoint to start from (generator, averaged generator, judge)")
    ap.add_argument("--pitch-lr-mult", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=100.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-clips", type=int, default=32)
    ap.add_argument("--Cf", type=int, default=256)
    ap.add_argument("--Cs", type=int, default=128)
    ap.add_argument("--nf", type=int, default=4)
    ap.add_argument("--ns", type=int, default=4)
    ap.add_argument("--stop-at", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    train_set = Corpus(args.data, "train")
    val_set = Corpus(args.data, "validation")
    train_set.pre = val_set.pre = PRE_ROLL
    bank = LogBank(SR).cuda()
    n_burn, n_len = int(args.burn * SR), int(args.len * SR)
    config = dict(Cf=args.Cf, Nf=args.Cf, Hf=3 * args.Cf, nf=args.nf,
                  Cs=args.Cs, Ns=args.Cs, Hs=2 * args.Cs, ns=args.ns)

    G = Vocoder(**config).cuda()
    D = Discriminators().cuda()
    named = list(G.named_parameters())
    pitch = [p for n, p in named if n.endswith("log_pitch")]
    rest = [p for n, p in named if not n.endswith("log_pitch")]
    opt_g = torch.optim.AdamW([dict(params=rest, lr_mult=1.0),
                               dict(params=pitch, lr_mult=args.pitch_lr_mult, weight_decay=0.0)],
                              lr=args.lr, betas=(0.8, 0.99), weight_decay=0.0)
    opt_d = torch.optim.AdamW(D.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=0.0)
    ema = copy.deepcopy(G).eval().requires_grad_(False)
    ema.checkpoint = False

    step = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cuda")
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"]); ema.load_state_dict(ck["ema"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        step = ck["step"]
        print(f"resumed at step {step}")
    elif args.init:
        ck = torch.load(args.init, map_location="cuda")
        G.load_state_dict(ck["G"]); ema.load_state_dict(ck["ema"]); opt_g.load_state_dict(ck["opt_g"])
        missing, _ = D.load_state_dict(ck["D"], strict=False)
        step = ck["step"]
        print(f"started from {args.init} (step {step}); new judge parts: {len(missing)} tensors")
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args) | dict(config=config), f, indent=1)
    print(f"generator params {sum(p.numel() for p in G.parameters()):,}, "
          f"discriminator params {sum(p.numel() for p in D.parameters()):,}", flush=True)

    def save():
        torch.save(dict(G=G.state_dict(), D=D.state_dict(), ema=ema.state_dict(),
                        opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict(),
                        step=step, config=config), ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    rng = random.Random(1234)
    val = [torch.cat([b["pre"], b["target"]], 1) for b in
           (collate([val_set.random_clip(rng, n_burn + n_len) for _ in range(args.batch)])
            for _ in range(args.val_clips // args.batch))]
    log = open(os.path.join(args.out, "log.csv"), "a", newline="")
    logw = csv.writer(log)
    eval_csv = os.path.join(args.out, "free_eval.csv")

    acc, t0 = {}, time.time()
    S1, s1_val = None, None
    if args.stage1:
        from stage1 import SpecCorpus, build_stage1
        ck1 = torch.load(args.stage1, map_location="cuda", weights_only=False)
        S1 = build_stage1(ck1["config"], checkpoint=False).cuda().eval().requires_grad_(False)
        S1.load_state_dict(ck1["ema"])
        s1_val = SpecCorpus(args.data, "validation")
        print(f"vocoder input: stage-1 frames from {args.stage1} (step {ck1['step']}), "
              f"real frames in {args.p_real:.0%} of batches", flush=True)
        ctx = int(args.s1_context * SR) // HOP * HOP
        source = stage1_batch_iter(train_set, n_burn + n_len, args.batch, step, ctx)
    else:
        source = ((a, None) for a in batch_iter(train_set, n_burn + n_len, args.batch, seed=step))
    mix_rng = random.Random(step + 99)
    for audio, ev in source:
        if step >= args.steps or (args.stop_at and step >= args.stop_at):
            break
        lr_scale = min(1.0, (step + 1) / args.warmup)
        for g in opt_g.param_groups:
            g["lr"] = args.lr * lr_scale * g["lr_mult"]
        adv_on = step >= args.disc_start

        frames = None
        if S1 is not None and mix_rng.random() >= args.p_real:
            frames = stage1_frames(S1, ev, (n_burn + n_len) // HOP, ctx // HOP)
        y, x, y_burn = run_clip(G, bank, audio, n_burn, with_burn=True, frames=frames)
        st = {}
        if adv_on:  # discriminator step
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ld = d_loss(D(x), D(y.detach()))
            opt_d.zero_grad(set_to_none=True)
            ld.backward()
            opt_d.step()
            st["d"] = ld.item()

        l1, sc = stft_loss(y, x)
        lg = args.w_stft * (l1 + sc)
        if args.w_bank:
            warm_real = audio[:, :PRE_ROLL + n_burn]
            warm_gen = torch.cat([audio[:, :PRE_ROLL], y_burn], 1)
            lb = bank_loss(bank, warm_gen, y, warm_real, x)
            lg = lg + args.w_bank * lb
            st["bank_db"] = lb.item() * 10 / 2.302585
        if args.w_band:
            lband = band_loss(y, x)
            lg = lg + args.w_band * lband
            st["band_db"] = lband.item() * 10 / 2.302585
        if args.w_low:
            llow = low_band_loss(y, x)
            lg = lg + args.w_low * llow
            st["low_db"] = llow.item() * 10 / 2.302585
        if adv_on:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                real_out = D(x)
                fake_out = D(y)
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
        st["l1"], st["sc"] = l1.item(), sc.item()
        for k, v in st.items():
            acc.setdefault(k, []).append(v)

        if step % args.log_every == 0:
            m = {k: sum(v) / len(v) for k, v in acc.items()}
            dt = time.time() - t0
            print(f"step {step:7d}  " + "  ".join(f"{k} {v:.4f}" for k, v in m.items())
                  + f"  {args.log_every / dt:.2f} steps/s", flush=True)
            for k, v in m.items():
                logw.writerow([step, k, f"{v:.5f}"])
            log.flush()
            acc, t0 = {}, time.time()

        if step % args.val_every == 0:
            with torch.no_grad():
                vl = []
                for i, a in enumerate(val):
                    yv, xv = run_clip(ema, bank, a.cuda(), n_burn, grad=False, noise_seed=i)
                    l1v, scv = stft_loss(yv, xv)
                    vl.append(l1v.item())
            r = free_eval(ema, bank, val_set, os.path.join(args.out, "samples", f"s{step}"))
            print(f"step {step:7d}  VALIDATION log-amp L1 {np.mean(vl):.4f}  free: corr {r['corr']:+.3f}  "
                  f"dB err {r['db_err']:.2f}  burst {r['burst']:.2f}  hiss {r['hiss']:+.1f} dB", flush=True)
            logw.writerow([step, "val_l1", f"{np.mean(vl):.5f}"]); log.flush()
            if S1 is not None:
                from stage1 import chain_eval
                rc = chain_eval(S1, ema, s1_val, bank, os.path.join(args.out, "samples", f"s{step}"))
                print(f"step {step:7d}  CHAIN (MIDI -> stage 1 -> vocoder): corr {rc['corr']:+.3f}  "
                      f"dB err {rc['db_err']:.2f}  hiss {rc['hiss']:+.1f} dB", flush=True)
                for k, v in rc.items():
                    logw.writerow([step, "chain_" + k, f"{v:.5f}"])
                log.flush()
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
