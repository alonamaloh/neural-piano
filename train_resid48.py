"""Step 5 of design/oscillator_vocoder.md: the residual ("noise and attacks") net.

Whole chain, MIDI -> 48 kHz stereo:
    KeyNetOsc (frozen)  -> partial powers q, partial frequencies, predicted frames, residual frames
    oscillators         -> one steady tone per partial and channel (no gradient: fixed by KeyNetOsc)
    residual net        -> r, from the predicted and residual frames (gan48.Vocoder48, small, no resonators)
    output              =  oscillators + r
trained against the real recording with the gan48 losses (spectral on L/R/M/S, filter bank,
bands, judges). The residual net learns to add what the oscillators lack: hammer and key
noise, knocks, pedal sounds, the faint top of bass notes, the noise floor, and level fixes.

    python3 train_resid48.py --stage1 runs/s1_osc_01/ckpt.pt --out runs/res48_01
"""

import argparse
import copy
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
import torch.utils.checkpoint

import stage1
from data48 import Corpus48
from gan import d_loss, fm_loss, g_adv_loss, stft_loss
from gan48 import (HOP, SR, SUB_HOP, STFT_SIZES48, Discriminators48, Vocoder48, bank48, lrms, norm_frames48,
                   stereo_losses)
from midi_features import clip_events, collate_events, load_performance
from stage1 import build_stage1, frame_features, YEAR_OF, YEARS

EVAL_FILES, EVAL_START, EVAL_SECONDS = [0, 20, 60, 100], 30, 3


class ChainData:
    """Audio (48 kHz stereo, memory-mapped) + MIDI of one split."""

    def __init__(self, root, split, label=None):
        self.audio = Corpus48(root, split)
        self.root = root
        self._perf = {}
        self.year = [label] * len(self.audio.rows) if label else [YEAR_OF[r["id"]] for r in self.audio.rows]

    def perf(self, i):
        if i not in self._perf:
            self._perf[i] = load_performance(os.path.join(self.root, "midi", self.audio.rows[i]["id"] + ".midi"))
        return self._perf[i]

    def item(self, i, start, n, pre, ctx):
        """audio [2, pre + n] from start - pre; MIDI events from start - ctx (seconds rel. to that)."""
        a = self.audio.clip(i, start, n, pre)
        ev = clip_events(self.perf(i), (start - ctx) / SR, (start + n + HOP) / SR)
        return a, ev, YEARS.index(self.year[i])


@torch.no_grad()
def keynet_parts(S1, ev, year, n_frames, dev):
    """KeyNetOsc over all frames of the events window -> (pred, resid [B, T, 2, nb], q [B, T, 2, 88, P], freqs [B, 88, P])."""
    feats = frame_features({k: v.to(dev) for k, v in ev.items()}, n_frames, dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred, _, info = S1(feats, None, year, parts=True)
    return pred.float(), info["resid"].float(), info["q"].float(), info["freqs"].float()


_PHASE = {}


def stereo_phase(dev):
    """Measured phase of R relative to L per (year, key, partial): data/tuning/stereo_phase.npz (analysis/fit_stereo.py)."""
    if dev not in _PHASE:
        t = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/tuning/stereo_phase.npz"))
        ty = [str(y) for y in t["years"]]
        _PHASE[dev] = torch.tensor(t["phase"][[ty.index(y) for y in YEARS]], dtype=torch.float32, device=dev)
    return _PHASE[dev]


def render_osc(q, freqs, n_samples, seed=0, chunk=256, floor=1e-5, year=None):
    """q [B, T, 2, 88, P] at 500 Hz, freqs [B, 88, P] -> [B, 2, n_samples] (GPU, chunked over partials).
    year [B] (indices into YEARS): the right channel's partials get the measured L/R phase offsets."""
    B, T, nc, K, P = q.shape
    # differentiable in q (end-to-end training); frequencies are used as fixed (gradients through cos(2 pi f t)
    # would be useless); without gradients (q from a frozen model) no graph is built
    A = 2 * torch.sqrt(q * np.exp(-16.0) + 1e-20)                          # amplitude per frame
    A = A.permute(0, 3, 4, 2, 1).reshape(B, K * P, nc, T)
    f = freqs.detach().reshape(B, K * P)
    dph = stereo_phase(q.device)[year].reshape(B, K * P) if year is not None else torch.zeros(B, K * P, device=q.device)
    g = torch.Generator(device=q.device).manual_seed(seed)
    out = torch.zeros(B, nc, n_samples, device=q.device)
    n = torch.arange(n_samples, device=q.device, dtype=torch.float64)
    # frame centres -> samples, linear interpolation (align_corners-style via grid of positions)
    pos = ((n + 0.5) / HOP - 0.5).clamp(0, T - 1)
    i0 = pos.floor().long().clamp(max=T - 2); wt = (pos - i0).float()
    for b in range(B):
        on = torch.nonzero((A[b].amax((1, 2)) > floor) & (f[b] < SR / 2)).flatten()
        for s in range(0, len(on), chunk):
            j = on[s:s + chunk]
            a = A[b, j]                                                     # [m, nc, T]
            ph = torch.rand(len(j), device=q.device, generator=g, dtype=torch.float64) * 2 * np.pi
            if a.requires_grad:      # end-to-end training: recompute the waveforms in the backward pass instead of storing them
                out[b] += torch.utils.checkpoint.checkpoint(_osc_chunk, a, f[b, j], ph, dph[b, j], i0, wt, n, use_reentrant=False)
            else:
                out[b] += _osc_chunk(a, f[b, j], ph, dph[b, j], i0, wt, n)
    return out


def _osc_chunk(a, fj, ph, dphj, i0, wt, n):
    """Sum of one chunk of partials: a [m, 2, T] frame amplitudes -> [2, n] audio (L, R with the stereo phase)."""
    ai = a[..., i0] * (1 - wt) + a[..., i0 + 1] * wt                        # [m, 2, n]
    arg = ((2 * np.pi * fj.double()[:, None] * n / SR + ph[:, None]) % (2 * np.pi)).float()
    return torch.stack([(ai[:, 0] * torch.cos(arg)).sum(0), (ai[:, 1] * torch.cos(arg + dphj[:, None])).sum(0)])


def chain(S1, R, bank, audio, ev, year, n_burn, ctx, dev, grad=True, noise_seed=None, osc_seed=0):
    """audio [B, 2, pre + n_burn + n]: real (pre-roll for the bank). Returns generated [B, 2, n],
    real [B, 2, n], generated burn-in [B, 2, n_burn], oscillators-only [B, 2, n]."""
    pre = bank.pre_roll
    n_total = audio.shape[-1] - pre                       # n_burn + n samples
    kc, kt = ctx // HOP, n_total // HOP
    pred, resid, q, freqs = keynet_parts(S1, ev, year, kc + kt, dev)
    pred, resid, q = pred[:, kc:], resid[:, kc:], q[:, kc:]
    osc = render_osc(q, freqs, n_total, seed=osc_seed, year=year)
    cond = resid if getattr(R, "cond", "both") == "resid" else torch.cat([pred, resid], -1)
    kb = n_burn // HOP
    gen = torch.Generator(device=dev).manual_seed(noise_seed) if noise_seed is not None else None
    B = cond.shape[0]
    noise = torch.randn(B, kt * SUB_HOP, R.n_noise, device=dev, generator=gen)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            sb, st = R(cond[:, :kb], noise[:, :kb * SUB_HOP])
        with torch.set_grad_enabled(grad):
            sm, _ = R(cond[:, kb:], noise[:, kb * SUB_HOP:], st)
    r = R.synth(torch.cat([sb, sm], -1))
    y = osc + r
    return y[..., n_burn:], audio[..., pre + n_burn:], y[..., :n_burn].detach(), osc[..., n_burn:]


def level_db(x, lo, hi):
    from scipy.signal import welch
    f, p = welch(x, SR, nperseg=4096)
    m = (f >= lo) & (f < hi)
    return 10 * np.log10(p[m].sum() + 1e-20)


@torch.no_grad()
def free_eval(S1, R, bank, val, out_dir, dev):
    """MIDI -> chain on the 4 fixed clips (10 s of MIDI context, 2 s of residual-net warm-up)."""
    from compare import corr
    from analysis.osc_ceiling import sharp
    os.makedirs(out_dir, exist_ok=True)
    m = {k: [] for k in ("corr", "db_err", "osc_db_err", "hiss", "air", "width", "h_0.5-1k", "h_1-2k", "h_2-4k")}
    pre, burn, ctx = bank.pre_roll, 2 * SR, 8 * SR
    for f in EVAL_FILES:
        s0 = (EVAL_START - 2) * SR
        a, ev, yi = val.item(f, s0, (2 + EVAL_SECONDS) * SR, pre, ctx)
        ev = {k: torch.from_numpy(v) for k, v in collate_events([ev]).items()}
        y, real, _, osc = chain(S1, R, bank, torch.from_numpy(a)[None].to(dev), ev, torch.tensor([yi], device=dev),
                                burn, ctx, dev, grad=False, noise_seed=f, osc_seed=f)
        y = y.clamp(-1, 1)
        sf.write(os.path.join(out_dir, f"chain_f{f}.wav"), y[0].T.cpu().numpy(), SR)
        sf.write(os.path.join(out_dir, f"osc_f{f}.wav"), osc[0].clamp(-1, 1).T.cpu().numpy(), SR)
        warm = torch.from_numpy(a)[None].to(dev)[..., pre + burn - SR:pre + burn]
        Rf = norm_frames48(bank, torch.cat([warm, real], -1), 1)[0, SR // HOP:].cpu().numpy()
        Gf = norm_frames48(bank, torch.cat([warm, y], -1), 1)[0, SR // HOP:].cpu().numpy()
        Of = norm_frames48(bank, torch.cat([warm, osc], -1), 1)[0, SR // HOP:].cpu().numpy()
        m["corr"].append(np.mean([corr(Gf[:, c], Rf[:, c]) for c in range(2)]))
        m["db_err"].append(np.abs(Gf - Rf).mean() * 3.0 * 10 / np.log(10))
        m["osc_db_err"].append(np.abs(Of - Rf).mean() * 3.0 * 10 / np.log(10))
        g, r = y[0].cpu().numpy(), real[0].cpu().numpy()
        m["hiss"].append(np.mean([level_db(g[c], 3000, 8000) - level_db(r[c], 3000, 8000) for c in range(2)]))
        m["air"].append(np.mean([level_db(g[c], 8000, 20000) - level_db(r[c], 8000, 20000) for c in range(2)]))
        sm = lambda x: 10 * np.log10(((x[0] - x[1]) ** 2).mean() / ((x[0] + x[1]) ** 2).mean())
        m["width"].append(sm(g) - sm(r))
        h, _ = sharp(g.mean(0).astype(np.float64), SR)
        m["h_0.5-1k"].append(h[1]); m["h_1-2k"].append(h[2]); m["h_2-4k"].append(h[3])
    return {k: float(np.mean(v)) for k, v in m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/maestro48s")
    ap.add_argument("--stage1", required=True, help="KeyNetOsc checkpoint (frozen)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--stop-at", type=int, default=0)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--burn", type=float, default=1.0)
    ap.add_argument("--len", type=float, default=1.0)
    ap.add_argument("--ctx", type=float, default=4.0, help="seconds of MIDI context for KeyNetOsc")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-d", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--disc-start", type=int, default=2000)
    ap.add_argument("--w-stft", type=float, default=45.0)
    ap.add_argument("--w-fm", type=float, default=2.0)
    ap.add_argument("--w-bank", type=float, default=20.0)
    ap.add_argument("--w-band", type=float, default=10.0)
    ap.add_argument("--w-low", type=float, default=10.0)
    ap.add_argument("--clip", type=float, default=100.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--Cf", type=int, default=128)
    ap.add_argument("--Cs", type=int, default=64)
    ap.add_argument("--nf", type=int, default=3)
    ap.add_argument("--ns", type=int, default=3)
    ap.add_argument("--init-voc", help="start the residual net (and the judges) from a train_gan48.py checkpoint; "
                    "it then sees only KeyNetOsc's residual frames (its own input format)")
    args = ap.parse_args()

    dev = "cuda"
    stage1.use_data(args.data)
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    train_set, val_set = ChainData(args.data, "train"), ChainData(args.data, "validation")
    bank = bank48().to(dev)
    pre = bank.pre_roll
    n_burn, n_len, ctx = int(args.burn * SR), int(args.len * SR), int(args.ctx * SR)
    assert n_burn % HOP == 0 and n_len % HOP == 0 and ctx % HOP == 0

    ck1 = torch.load(args.stage1, map_location=dev, weights_only=False)
    S1 = build_stage1(ck1["config"], checkpoint=False).to(dev).eval().requires_grad_(False)
    S1.load_state_dict(ck1["ema"], strict=False)       # older KeyNetOsc checkpoints lack pan_year
    nb = S1.n_bins
    ckv = torch.load(args.init_voc, map_location=dev) if args.init_voc else None
    if ckv is not None:
        config = dict(ckv["config"], cond="resid")
    elif os.path.exists(ckpt_path) and "cond" in torch.load(ckpt_path, map_location="cpu")["config"]:
        config = torch.load(ckpt_path, map_location="cpu")["config"]
    else:
        config = dict(n_bins=2 * nb, Cf=args.Cf, Nf=args.Cf, Hf=3 * args.Cf, nf=args.nf,
                      Cs=args.Cs, Ns=args.Cs, Hs=2 * args.Cs, ns=args.ns, resonators_per_key=0, cond="both")
    R = Vocoder48(**{k: v for k, v in config.items() if k != "cond"}).to(dev)
    R.cond = config["cond"]
    if ckv is None and not os.path.exists(ckpt_path):
        with torch.no_grad():           # start from "oscillators alone": the residual begins silent
            R.out.weight.zero_(); R.out.bias.zero_()
    D = Discriminators48().to(dev)
    opt_g = torch.optim.AdamW(R.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=0.0)
    opt_d = torch.optim.AdamW(D.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=0.0)
    step = 0
    if ckv is not None and not os.path.exists(ckpt_path):
        R.load_state_dict(ckv["ema"]); D.load_state_dict(ckv["D"])
        print(f"residual net and judges from {args.init_voc} (step {ckv['step']}); input: residual frames only", flush=True)
    ema = copy.deepcopy(R).eval().requires_grad_(False)
    ema.cond = R.cond
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev)
        R.load_state_dict(ck["G"]); D.load_state_dict(ck["D"]); ema.load_state_dict(ck["ema"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        step = ck["step"]
        print(f"resumed at step {step}")
    ema.checkpoint = False
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args) | dict(config=config, stage1_step=ck1["step"]), f, indent=1)
    print(f"stage 1: {args.stage1} (step {ck1['step']}); residual net params {sum(p.numel() for p in R.parameters()):,}, "
          f"judge params {sum(p.numel() for p in D.parameters()):,}", flush=True)

    def save():
        torch.save(dict(G=R.state_dict(), D=D.state_dict(), ema=ema.state_dict(), opt_g=opt_g.state_dict(),
                        opt_d=opt_d.state_dict(), step=step, config=config, stage1=args.stage1), ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    bq = queue.Queue(maxsize=6)

    def producer(seed):
        rng = random.Random(seed)
        n = n_burn + n_len
        with ThreadPoolExecutor(8) as ex:
            while True:
                pos = [train_set.audio.random_pos(rng, n) for _ in range(args.batch)]
                pos = [(i, max(s, ctx + 1)) for i, s in pos]
                items = list(ex.map(lambda p: train_set.item(p[0], p[1], n, pre, ctx), pos))
                a = torch.from_numpy(np.stack([x[0] for x in items])).pin_memory()
                ev = {k: torch.from_numpy(v) for k, v in collate_events([x[1] for x in items]).items()}
                bq.put((a, ev, torch.tensor([x[2] for x in items])))

    threading.Thread(target=producer, args=(step,), daemon=True).start()
    log = open(os.path.join(args.out, "log.csv"), "a", newline="")
    logw = csv.writer(log)
    eval_csv = os.path.join(args.out, "free_eval.csv")
    acc, t0 = {}, time.time()
    while step < args.steps and not (args.stop_at and step >= args.stop_at):
        a, ev, yr = bq.get()
        audio, yr = a.to(dev, non_blocking=True), yr.to(dev)
        lr_scale = min(1.0, (step + 1) / args.warmup)
        for g in opt_g.param_groups:
            g["lr"] = args.lr * lr_scale
        adv_on = step >= args.disc_start
        y, x, y_burn, _ = chain(S1, R, bank, audio, ev, yr, n_burn, ctx, dev, osc_seed=step)
        st = {}
        if adv_on:
            xd, yd = x.flatten(0, 1), y.flatten(0, 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ld = d_loss(D(xd), D(yd.detach()))
            opt_d.zero_grad(set_to_none=True)
            ld.backward()
            opt_d.step()
            st["d"] = ld.item()
        warm_real = audio[..., :pre + n_burn]
        warm_gen = torch.cat([audio[..., :pre], y_burn], -1)
        L = stereo_losses(bank, y, x, warm_gen, warm_real)
        lg = (args.w_stft * (L["l1"] + L["sc"]) + args.w_bank * L["bank"] + args.w_band * L["band"]
              + args.w_low * L["low"])
        if adv_on:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                real_out, fake_out = D(xd), D(yd)
                adv, fm = g_adv_loss(fake_out), fm_loss(real_out, fake_out)
            lg = lg + adv + args.w_fm * fm
            st["adv"], st["fm"] = adv.item(), fm.item()
        opt_g.zero_grad(set_to_none=True)
        lg.backward()
        st["gnorm"] = torch.nn.utils.clip_grad_norm_(R.parameters(), args.clip).item()
        opt_g.step()
        step += 1
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(R.parameters()), 1 - args.ema)
        for k, v in L.items():
            st[k if k in ("l1", "sc") else k + "_db"] = v.item() * (1 if k in ("l1", "sc") else 10 / 2.302585)
        for k, v in st.items():
            acc.setdefault(k, []).append(v)
        if step % args.log_every == 0:
            mm = {k: sum(v) / len(v) for k, v in acc.items()}
            print(f"step {step:7d}  " + "  ".join(f"{k} {v:.4f}" for k, v in mm.items())
                  + f"  {args.log_every / (time.time() - t0):.2f} steps/s  "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
            for k, v in mm.items():
                logw.writerow([step, k, f"{v:.5f}"])
            log.flush()
            acc, t0 = {}, time.time()
        if step % args.val_every == 0:
            r = free_eval(S1, ema, bank, val_set, os.path.join(args.out, "samples", f"s{step}"), dev)
            print(f"step {step:7d}  VALIDATION chain: corr {r['corr']:+.3f}  dB err {r['db_err']:.2f} "
                  f"(oscillators alone {r['osc_db_err']:.2f})  hiss {r['hiss']:+.1f} dB  air {r['air']:+.1f} dB  "
                  f"width {r['width']:+.1f} dB  line height 0.5-1k/1-2k/2-4k {r['h_0.5-1k']:.1f}/{r['h_1-2k']:.1f}/"
                  f"{r['h_2-4k']:.1f} dB", flush=True)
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
