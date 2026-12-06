"""Train the two-branch residual (resid2.py) on top of the frozen KeyNetOsc and its oscillators.

Phase 1, --distill TEACHER: the two branches learn to reproduce a trained single residual net
(train_resid48.py checkpoint) from the split inputs. Spectral losses against the teacher's audio;
no real audio needed (MIDI only), no oscillators.
Phase 2 (no --distill): oscillators + mechanical + ambient against the real recordings, with the
gan48 losses and judges (from --init-judges, e.g. the teacher's checkpoint).

    python3 train_resid2.py --stage1 runs/s1_osc_04/ckpt_10000.pt --distill runs/res48_02/ckpt_24000.pt --out runs/res2_01 --steps 6000
    python3 train_resid2.py --stage1 runs/s1_osc_04/ckpt_10000.pt --init runs/res2_01/ckpt.pt --init-judges runs/res48_02/ckpt_24000.pt --out runs/res2_02
"""
import argparse
import math
import copy
import shutil
import csv
import json
import os
import queue
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
import torch

import stage1
from gan import d_loss, fm_loss, g_adv_loss, stft_loss
from gan48 import HOP, SR, SUB_HOP, STFT_SIZES48, Discriminators48, Vocoder48, bank48, lrms, norm_frames48, stereo_losses, band_loss48
from midi_features import collate_events
from resid2 import AmbientBranch, MechBranch, N_BANDS, make_noise_bank
from stage1 import build_stage1
from train_resid48 import ChainData, keynet_parts, render_osc, level_db, EVAL_FILES, EVAL_START, EVAL_SECONDS
from room_render import partial_room, wet_power, render_wet, noise_tail


def attack_loss(y, x, ev, k0, nk, dev, win_s=0.03, n_fft=256, hop=64):
    """The first win_s seconds after every key strike (from the MIDI), compared with a short window (n_fft 256: 5 ms):
    mean |log magnitude difference| over those STFT frames. The other losses use long windows, in which a 5 ms
    hammer click barely counts. Returns (loss, fraction of attack frames)."""
    feats = stage1.frame_features({k: v.to(dev) for k, v in ev.items()}, k0 + nk, dev)[:, k0:]
    enc = lambda t: math.log1p(t / 1e-3) / math.log1p(30.0 / 1e-3)
    att = ((feats[..., 0:88] > 0) & (feats[..., 176:264] < enc(win_s))).any(-1)                       # [B, nk] 2 ms frames
    win = torch.hann_window(n_fft, device=y.device)
    Y = torch.stft(y.flatten(0, 1).float(), n_fft, hop, window=win, return_complex=True).abs()
    X = torch.stft(x.flatten(0, 1).float(), n_fft, hop, window=win, return_complex=True).abs()
    Ts = Y.shape[-1]
    idx = (torch.arange(Ts, device=y.device) * hop // HOP).clamp(max=nk - 1)
    m = att[:, idx].repeat_interleave(y.shape[1], 0).float()[:, None, :]                              # [B * ch, 1, Ts]
    d = (torch.log(Y + 1e-5) - torch.log(X + 1e-5)).abs()
    return (d * m).sum() / (m.sum() * Y.shape[1]).clamp(min=1.0), att.float().mean().item()


def sep_loss(m, y, ev, k0, nk, dev, margin_db=25.0):
    """Hammer-and-key branch power m vs the whole output y per 2 ms frame, on the frames with no key struck in the last
    0.2 s and no key released in the last 0.15 s (from the MIDI): hinge on (m - y) above -margin_db, in units of 10 dB.
    Returns (loss, fraction of quiet frames)."""
    feats = stage1.frame_features({k: v.to(dev) for k, v in ev.items()}, k0 + nk, dev)[:, k0:]       # [B, nk, 355]
    enc = lambda t: math.log1p(t / 1e-3) / math.log1p(30.0 / 1e-3)
    struck = (feats[..., 0:88] > 0) & (feats[..., 176:264] < enc(0.2))
    released = (feats[..., 0:88] > 0) & (feats[..., 88:176] < 0.5) & (feats[..., 264:352] < enc(0.15))
    quiet = ~(struck | released).any(-1)                                                               # [B, nk]
    pm = m.float().pow(2).mean(1).unflatten(-1, (-1, HOP))[:, :nk].mean(-1)                            # [B, nk]
    py = y.float().pow(2).mean(1).unflatten(-1, (-1, HOP))[:, :nk].mean(-1)
    d = 10 * torch.log10((pm + 1e-12) / (py + 1e-12)) + margin_db
    q = quiet.float()
    return (torch.relu(d) * q).sum() / q.sum().clamp(min=1.0) / 10.0, q.mean().item()


def over_loss(y, x, n_fft=2048, hop=512, margin_db=3.0, f_split=2000.0):
    """One-sided: how much the generated audio is LOUDER than the real one, per STFT bin, beyond margin_db
    (log magnitude, nats). Bins above f_split count fully, those below at 0.3: aimed at excess hiss and
    hammer/action noise, which the two-sided losses tolerate when the judges don't object."""
    win = torch.hann_window(n_fft, device=y.device)
    Y = torch.stft(y.flatten(0, 1).float(), n_fft, hop, window=win, return_complex=True).abs()
    X = torch.stft(x.flatten(0, 1).float(), n_fft, hop, window=win, return_complex=True).abs()
    d = torch.log(Y + 1e-5) - torch.log(X + 1e-5) - margin_db / 20 * math.log(10)
    f = torch.arange(Y.shape[1], device=y.device) * SR / n_fft
    w = torch.where(f >= f_split, 1.0, 0.3)[None, :, None]
    return (torch.relu(d) * w).mean() / w.mean()


def osc_audio(info, kc, n, seed, year, bank=None, gen=None):
    """The oscillators as the plugin plays them: the dry partials, plus the learned hall tail (wet oscillators)
    when the tone model has a room (Reverb 100%)."""
    osc = render_osc(info["q"][:, kc:], info["freqs"], n, seed=seed, year=year)
    if "room_a" in info:
        pa, pg = partial_room(info["room_a"], info["room_g"], info["freqs"])
        qt = wet_power(info["q"], pa, pg)                                    # tail over the whole clip, incl. context
        osc = osc + render_wet(qt[:, kc:], info["freqs"], n, seed=seed + 7919)
        if bank is not None:                     # the hall tail of the noise (thud, action), as the engine plays it
            osc = osc + noise_tail(info, kc, n, band_noise(bank, osc.shape[0], n, gen))
    return osc


def stage1_all(S1, ev, year, n_frames, dev, grad=False):
    feats = stage1.frame_features({k: v.to(dev) for k, v in ev.items()}, n_frames, dev)
    with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
        pred, _, info = S1(feats, None, year, parts=True)
    return pred.float(), {k: (v.float() if torch.is_tensor(v) else v) for k, v in info.items()}


def band_noise(bank, B, n, gen):
    """Random excerpts of the noise bank: [B, 2, N_BANDS, n]."""
    L = bank.shape[-1]
    out = []
    for _ in range(B):
        o = int((torch.rand(1, device=gen.device, generator=gen).item()) * (L - n))
        out.append(bank[:, :, o:o + n])
    return torch.stack(out).float()


def run_resid2(mech_b, amb_b, info, pred, kc, n_burn, n_len, dev, bank, gen, grad=True):
    """Mechanical + ambient audio for the burn + main part: [B, 2, n_burn + n_len] (burn without gradient)."""
    mech, floor = info["mech"][:, kc:], info["floor"]
    pred = pred[:, kc:]
    B, T = mech.shape[:2]
    floor_frames = floor.expand(B, T, -1, -1)
    kb = n_burn // HOP
    nz = torch.randn(B, T * SUB_HOP, mech_b.n_noise, device=dev, generator=gen)
    bn = band_noise(bank, B, T * HOP, gen)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            sb, st_m = mech_b(mech[:, :kb], nz[:, :kb * SUB_HOP])
        with torch.set_grad_enabled(grad):
            sm, _ = mech_b(mech[:, kb:], nz[:, kb * SUB_HOP:], st_m)
    m_audio = mech_b.voc.synth(torch.cat([sb, sm], -1))
    with torch.no_grad():
        a_burn, st_a = amb_b(floor_frames[:, :kb], pred[:, :kb], bn[..., :kb * HOP])
    with torch.set_grad_enabled(grad):
        a_main, _ = amb_b(floor_frames[:, kb:], pred[:, kb:], bn[..., kb * HOP:], st_a)
    a_audio = torch.cat([a_burn, a_main], -1)
    return m_audio, a_audio


@torch.no_grad()
def teacher_audio(Rt, info, kc, n_burn, dev, seed):
    resid = info["resid"][:, kc:]
    B, T = resid.shape[:2]
    g = torch.Generator(device=dev).manual_seed(seed)
    nz = torch.randn(B, T * SUB_HOP, Rt.n_noise, device=dev, generator=g)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        sub, _ = Rt(resid, nz)
    return Rt.synth(sub)


@torch.no_grad()
def eval2(S1, mech_b, amb_b, bank_lb, val, out_dir, dev, bank):
    """The 4 fixed clips: oscillators + mechanical + ambient vs. real; also writes the parts and 'room 0'."""
    from compare import corr
    from analysis.osc_ceiling import sharp
    os.makedirs(out_dir, exist_ok=True)
    m = {k: [] for k in ("corr", "db_err", "hiss", "air", "width", "amb_share_db", "h_0.5-1k", "h_1-2k", "h_2-4k")}
    pre, burn, ctx = bank_lb.pre_roll, 2 * SR, 8 * SR
    kc = ctx // HOP
    for f in EVAL_FILES:
        a, ev, yi = val.item(f, (EVAL_START - 2) * SR, (2 + EVAL_SECONDS) * SR, pre, ctx)
        ev = {k: torch.from_numpy(v) for k, v in collate_events([ev]).items()}
        yr = torch.tensor([yi], device=dev)
        n = (2 + EVAL_SECONDS) * SR
        pred, info = stage1_all(S1, ev, yr, kc + n // HOP, dev)
        g = torch.Generator(device=dev).manual_seed(f)
        ma, aa = run_resid2(mech_b, amb_b, info, pred, kc, burn, EVAL_SECONDS * SR, dev, bank, g, grad=False)
        osc = osc_audio(info, kc, n, f, yr, bank, g)
        cut = lambda z: z[..., burn:]
        y, real = cut(osc + ma + aa).clamp(-1, 1), torch.from_numpy(a)[None].to(dev)[..., pre + burn:]
        for name, z in (("chain", y), ("room0", cut(osc + ma)), ("mech", cut(ma)), ("ambient", cut(aa))):
            sf.write(os.path.join(out_dir, f"{name}_f{f}.wav"), z[0].clamp(-1, 1).T.cpu().numpy(), SR)
        warm = torch.from_numpy(a)[None].to(dev)[..., pre + burn - SR:pre + burn]
        Rf = norm_frames48(bank_lb, torch.cat([warm, real], -1), 1)[0, SR // HOP:].cpu().numpy()
        Gf = norm_frames48(bank_lb, torch.cat([warm, y], -1), 1)[0, SR // HOP:].cpu().numpy()
        m["corr"].append(np.mean([corr(Gf[:, c], Rf[:, c]) for c in range(2)]))
        m["db_err"].append(np.abs(Gf - Rf).mean() * 3.0 * 10 / np.log(10))
        gy, r = y[0].cpu().numpy(), real[0].cpu().numpy()
        m["hiss"].append(np.mean([level_db(gy[c], 3000, 8000) - level_db(r[c], 3000, 8000) for c in range(2)]))
        m["air"].append(np.mean([level_db(gy[c], 8000, 20000) - level_db(r[c], 8000, 20000) for c in range(2)]))
        sm = lambda z: 10 * np.log10(((z[0] - z[1]) ** 2).mean() / ((z[0] + z[1]) ** 2).mean())
        m["width"].append(sm(gy) - sm(r))
        m["amb_share_db"].append(10 * np.log10((cut(aa) ** 2).mean().item() / max((cut(ma + aa) ** 2).mean().item(), 1e-20) + 1e-20))
        h, _ = sharp(gy.mean(0).astype(np.float64), SR)
        m["h_0.5-1k"].append(h[1]); m["h_1-2k"].append(h[2]); m["h_2-4k"].append(h[3])
    return {k: float(np.mean(v)) for k, v in m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/maestro48s")
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--distill", help="teacher: a train_resid48.py checkpoint (phase 1)")
    ap.add_argument("--init", help="two-branch checkpoint to start from (phase 2)")
    ap.add_argument("--init-judges", help="checkpoint whose judges (D) to start from (phase 2)")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--burn", type=float, default=1.0)
    ap.add_argument("--len", type=float, default=1.0)
    ap.add_argument("--ctx", type=float, default=4.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr-d", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--Cs", type=int, default=64)
    ap.add_argument("--Cf", type=int, default=96)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--w-over", type=float, default=0.0, help="weight of the one-sided over-production penalty")
    ap.add_argument("--over-margin", type=float, default=3.0, help="dB louder than real before the penalty starts")
    ap.add_argument("--over-split", type=float, default=2000.0, help="Hz: full weight above, 0.3 below (0: full weight everywhere)")
    ap.add_argument("--extra-data", help="another dataset trained as one more year (e.g. data/smd48)")
    ap.add_argument("--extra-label", default="3000")
    ap.add_argument("--extra-weight", type=float, default=0.2)
    ap.add_argument("--train-tone", action="store_true", help="end-to-end: train the tone network from the audio (noise network frozen)")
    ap.add_argument("--lr-tone", type=float, default=2e-5)
    ap.add_argument("--w-frame", type=float, default=10.0, help="anchor: weight of the tone network's frame error vs the real frames")
    ap.add_argument("--w-att", type=float, default=0.0, help="weight of the attack loss (first 30 ms after strikes, 5 ms window)")
    ap.add_argument("--joint", action="store_true", help="with --train-tone: the noise network learns too")
    ap.add_argument("--w-sep", type=float, default=0.0, help="weight of the separation penalty (hammer branch quiet between notes)")
    ap.add_argument("--sep-db", type=float, default=25.0, help="the hammer branch must stay this far below the whole output between notes")
    ap.add_argument("--freeze-mech", action="store_true", help="train the room (ambient) branch only")
    ap.add_argument("--init-ema", action="store_true", help="start from the --init checkpoint's averaged (EMA) weights")
    ap.add_argument("--keep-every", type=int, default=0, help="keep a copy of the checkpoint every N steps (pick by separation test)")
    args = ap.parse_args()
    dev = "cuda"
    stage1.use_data(args.data)
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    distill = args.distill is not None
    train_set, val_set = ChainData(args.data, "train"), ChainData(args.data, "validation")
    extra_set = None
    if args.extra_data:                       # another dataset as one more "year" (e.g. SMD, label 3000)
        stage1.add_year(args.extra_label)
        extra_set = ChainData(args.extra_data, "train", label=args.extra_label)
    bank_lb = bank48().to(dev)
    pre = bank_lb.pre_roll
    n_burn, n_len, ctx = int(args.burn * SR), int(args.len * SR), int(args.ctx * SR)

    ck1 = torch.load(args.stage1, map_location=dev, weights_only=False)
    S1 = build_stage1(ck1["config"], checkpoint=args.train_tone).to(dev).eval().requires_grad_(False)
    S1.load_state_dict(ck1["ema"], strict=False)
    mech_b = MechBranch(Cf=args.Cf, Cs=args.Cs).to(dev)
    amb_b = AmbientBranch().to(dev)
    if args.train_tone:                        # end-to-end: the tone network learns from the audio (and, with --joint, the noise network)
        if not args.joint:
            mech_b.requires_grad_(False); amb_b.requires_grad_(False)
        S1.requires_grad_(True)
        params = [p for p in S1.parameters()]
        ema_s1 = copy.deepcopy(S1).requires_grad_(False)
        ema_s1.checkpoint = False
    elif args.freeze_mech:                     # only the room branch learns (keeps "Room & noise" from losing the background)
        mech_b.requires_grad_(False)
        params = list(amb_b.parameters())
    else:
        params = list(mech_b.parameters()) + list(amb_b.parameters())
    groups = [dict(params=params, lr=args.lr_tone if args.train_tone else args.lr)]
    if args.train_tone and args.joint:
        groups.append(dict(params=list(mech_b.parameters()) + list(amb_b.parameters()), lr=args.lr))
        params = params + groups[1]["params"]
    for g_ in groups: g_["base_lr"] = g_["lr"]
    opt = torch.optim.AdamW(groups, betas=(0.8, 0.99), weight_decay=0.0)
    Rt = None
    if distill:
        ckt = torch.load(args.distill, map_location=dev)
        Rt = Vocoder48(**{k: v for k, v in ckt["config"].items() if k != "cond"}, checkpoint=False).to(dev).eval().requires_grad_(False)
        Rt.load_state_dict(ckt["ema"])
    D = opt_d = None
    if not distill:
        D = Discriminators48().to(dev)
        opt_d = torch.optim.AdamW(D.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=0.0)
    step = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev)
        mech_b.load_state_dict(ck["mech"]); amb_b.load_state_dict(ck["amb"]); opt.load_state_dict(ck["opt"])
        if D is not None and "D" in ck: D.load_state_dict(ck["D"]); opt_d.load_state_dict(ck["opt_d"])
        if args.train_tone and "s1" in ck:
            S1.load_state_dict(ck["s1"]); ema_s1.load_state_dict(ck["ema_s1"])
        step = ck["step"]
        print(f"resumed at step {step}")
    else:
        if args.init:
            ck = torch.load(args.init, map_location=dev)
            src = ("ema_mech", "ema_amb") if args.init_ema else ("mech", "amb")
            mech_b.load_state_dict(ck[src[0]]); amb_b.load_state_dict(ck[src[1]])
            print(f"branches from {args.init} (step {ck['step']}, {'averaged' if args.init_ema else 'raw'} weights)")
        if D is not None and args.init_judges:
            D.load_state_dict(torch.load(args.init_judges, map_location=dev)["D"])
            print(f"judges from {args.init_judges}")
    ema_m, ema_a = copy.deepcopy(mech_b).eval().requires_grad_(False), copy.deepcopy(amb_b).eval().requires_grad_(False)
    if os.path.exists(ckpt_path):
        ema_m.load_state_dict(ck["ema_mech"]); ema_a.load_state_dict(ck["ema_amb"])
    ema_m.voc.checkpoint = False
    config = dict(Cf=args.Cf, Cs=args.Cs)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args) | dict(config=config), f, indent=1)
    print(f"mechanical branch {sum(p.numel() for p in mech_b.parameters()):,} params, ambient {sum(p.numel() for p in amb_b.parameters()):,}"
          + ("" if distill else f", judges {sum(p.numel() for p in D.parameters()):,}"), flush=True)

    noise_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "noise_bank.npy")
    nb = np.load(noise_path) if os.path.exists(noise_path) else make_noise_bank(60.0, path=noise_path)
    bank = torch.from_numpy(nb).to(dev)                                          # float16 [2, NB, L]

    def save():
        d = dict(mech=mech_b.state_dict(), amb=amb_b.state_dict(), ema_mech=ema_m.state_dict(), ema_amb=ema_a.state_dict(),
                 opt=opt.state_dict(), step=step, config=config, stage1=args.stage1)
        if D is not None: d |= dict(D=D.state_dict(), opt_d=opt_d.state_dict())
        if args.train_tone:
            d |= dict(s1=S1.state_dict(), ema_s1=ema_s1.state_dict())
            # the tone network in the usual stage-1 format (export_osc48.py --stage1, the analysis tools)
            s1ck = dict(config=ck1["config"], ema=ema_s1.state_dict(), step=step, init=args.stage1)
            torch.save(s1ck, os.path.join(args.out, "s1.pt.tmp")); os.replace(os.path.join(args.out, "s1.pt.tmp"), os.path.join(args.out, "s1.pt"))
        torch.save(d, ckpt_path + ".tmp"); os.replace(ckpt_path + ".tmp", ckpt_path)

    bq = queue.Queue(maxsize=6)

    def producer(seed):
        rng = random.Random(seed)
        n = n_burn + n_len
        with ThreadPoolExecutor(8) as ex:
            while True:
                dss = [extra_set if (extra_set is not None and rng.random() < args.extra_weight) else train_set
                       for _ in range(args.batch)]
                pos = [(ds,) + ds.audio.random_pos(rng, n) for ds in dss]
                pos = [(ds, i, max(s, ctx + 1)) for ds, i, s in pos]
                if distill:     # MIDI only
                    items = [(None, __import__("midi_features").clip_events(ds.perf(i), (s - ctx) / SR, (s + n + HOP) / SR),
                              stage1.YEARS.index(ds.year[i])) for ds, i, s in pos]
                    a = None
                else:
                    items = list(ex.map(lambda p: p[0].item(p[1], p[2], n, pre, ctx), pos))
                    a = torch.from_numpy(np.stack([x[0] for x in items])).pin_memory()
                ev = {k: torch.from_numpy(v) for k, v in collate_events([x[1] for x in items]).items()}
                bq.put((a, ev, torch.tensor([x[2] for x in items])))

    threading.Thread(target=producer, args=(step,), daemon=True).start()
    log = open(os.path.join(args.out, "log.csv"), "a", newline="")
    logw = csv.writer(log)
    acc, t0 = {}, time.time()
    gen = torch.Generator(device=dev).manual_seed(step)
    kc, kt = ctx // HOP, (n_burn + n_len) // HOP
    while step < args.steps:
        a, ev, yr = bq.get()
        yr = yr.to(dev)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * min(1.0, (step + 1) / args.warmup)
        pred, info = stage1_all(S1, ev, yr, kc + kt, dev, grad=args.train_tone)
        m_audio, a_audio = run_resid2(mech_b, amb_b, info, pred, kc, n_burn, n_len, dev, bank, gen)
        y_res = m_audio + a_audio
        st = {}
        if distill:
            target = teacher_audio(Rt, info, kc, n_burn, dev, seed=step)
            y, x = y_res[..., n_burn:], target[..., n_burn:]
            Y, X = lrms(y), lrms(x)
            l1, sc = stft_loss(Y, X, STFT_SIZES48)
            lb = band_loss48(Y, X)
            loss = 45 * (l1 + sc) + 10 * lb
            st |= dict(l1=l1.item(), sc=sc.item(), band_db=lb.item() * 10 / 2.302585)
        else:
            audio = a.to(dev, non_blocking=True)
            osc = osc_audio(info, kc, n_burn + n_len, step, yr, bank, gen)
            yfull = osc + y_res
            y, x, y_burn = yfull[..., n_burn:], audio[..., pre + n_burn:], yfull[..., :n_burn].detach()
            xd, yd = x.flatten(0, 1), y.flatten(0, 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ld = d_loss(D(xd), D(yd.detach()))
            opt_d.zero_grad(set_to_none=True); ld.backward(); opt_d.step()
            L = stereo_losses(bank_lb, y, x, torch.cat([audio[..., :pre], y_burn], -1), audio[..., :pre + n_burn])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ro, fo = D(xd), D(yd)
                adv, fm = g_adv_loss(fo), fm_loss(ro, fo)
            loss = 45 * (L["l1"] + L["sc"]) + 20 * L["bank"] + 10 * L["band"] + 10 * L["low"] + adv + 2 * fm
            if args.train_tone and args.w_frame:      # anchor: the tone network's frames still match the real audio's frames
                with torch.no_grad():
                    tf = norm_frames48(bank_lb, audio[..., n_burn:pre + n_burn + n_len], 1)[:, -(n_len // HOP):]   # warm-up + main part only
                lf = (pred[:, -(n_len // HOP):] - tf).abs().mean()
                loss = loss + args.w_frame * lf
                st["frame_db"] = lf.item() * 3 * 10 / 2.302585
            if args.w_att:                            # the hammer click: first 30 ms after each strike, short window
                la, af = attack_loss(y, x, ev, kc + n_burn // HOP, n_len // HOP, dev)
                loss = loss + args.w_att * la
                st["att"] = la.item(); st["att_frac"] = af
            if args.w_sep:                            # separation: the hammer-and-key branch stays quiet between notes
                ls_, qf = sep_loss(m_audio[..., n_burn:], y, ev, kc + n_burn // HOP, n_len // HOP, dev, args.sep_db)
                loss = loss + args.w_sep * ls_
                st["sep"] = ls_.item(); st["quiet"] = qf
            if args.w_over:
                lo = over_loss(y, x, margin_db=args.over_margin, f_split=args.over_split)
                loss = loss + args.w_over * lo
                st["over_db"] = lo.item() * 20 / 2.302585
            st |= dict(d=ld.item(), adv=adv.item(), fm=fm.item(), l1=L["l1"].item(), bank_db=L["bank"].item() * 10 / 2.302585)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = [torch.nn.utils.clip_grad_norm_(g_["params"], 100.0).item() for g_ in opt.param_groups]   # each part clipped on its own
        st["gnorm"] = gn[0]
        if len(gn) > 1: st["gnorm_noise"] = gn[1]
        opt.step()
        step += 1
        with torch.no_grad():
            torch._foreach_lerp_(list(ema_m.parameters()) + list(ema_a.parameters()),
                                 list(mech_b.parameters()) + list(amb_b.parameters()), 0.001)
            if args.train_tone:
                torch._foreach_lerp_(list(ema_s1.parameters()), list(S1.parameters()), 0.002)
        st["amb_db"] = 10 * np.log10((a_audio[..., n_burn:].float() ** 2).mean().item() / max((y_res[..., n_burn:].float() ** 2).mean().item(), 1e-20) + 1e-20)
        for k, v in st.items():
            acc.setdefault(k, []).append(v)
        if step % args.log_every == 0:
            mm = {k: sum(v) / len(v) for k, v in acc.items()}
            print(f"step {step:7d}  " + "  ".join(f"{k} {v:.4f}" for k, v in mm.items())
                  + f"  {args.log_every / (time.time() - t0):.2f} steps/s  {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
            for k, v in mm.items(): logw.writerow([step, k, f"{v:.5f}"])
            log.flush(); acc, t0 = {}, time.time()
        if step % args.val_every == 0 or step == args.steps:
            save()
            if args.keep_every and step % args.keep_every == 0:
                shutil.copy(ckpt_path, os.path.join(args.out, f"ckpt_{step}.pt"))
            if not distill or step % (2 * args.val_every) == 0 or step == args.steps:
                r = eval2(ema_s1 if args.train_tone else S1, ema_m, ema_a, bank_lb, val_set, os.path.join(args.out, "samples", f"s{step}"), dev, bank)
                print(f"step {step:7d}  VALIDATION chain: corr {r['corr']:+.3f}  dB err {r['db_err']:.2f}  hiss {r['hiss']:+.1f} dB  "
                      f"air {r['air']:+.1f} dB  width {r['width']:+.1f} dB  ambient share {r['amb_share_db']:+.1f} dB  "
                      f"line height {r['h_0.5-1k']:.1f}/{r['h_1-2k']:.1f}/{r['h_2-4k']:.1f} dB", flush=True)
            print(f"step {step:7d}  saved", flush=True)
            t0 = time.time()
    save()


if __name__ == "__main__":
    main()
