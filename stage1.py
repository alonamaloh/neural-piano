"""Stage 1: MIDI -> log filter-bank spectrogram (the vocoder's input).

    python3 stage1.py train --out runs/s1_01 --vocoder runs/gan05/ckpt.pt
    python3 stage1.py render runs/s1_01/ckpt.pt runs/gan05/ckpt.pt song.midi out.wav

Model (SpecNet): per 5 ms frame, the MIDI state at the END of the frame
(355 features, midi_features.py) -> Linear -> causal ComplexGatedBlocks at
200 Hz -> Linear -> 196 normalized log-power bins. Not autoregressive: it
never sees its own past output (past frames can be grafted in later with
zero-initialized weights). Loss: L1 on normalized log power (median-like).

Data: MIDI (parsed in RAM) and the spectrograms from precompute_spec.py
(uint8, memory-mapped). No audio needed for training.

Evaluation every --val-every steps (averaged weights):
  - spectrogram dB error on fixed validation clips
  - the whole chain on the 4 eval_free clips (validation files 0, 20, 60,
    100; 3 s at 30 s): MIDI -> stage 1 -> vocoder -> audio, saved as wav and
    scored against the real recording like eval_free.py.
"""

import argparse
import copy
import csv
import json
import math
import os
import random
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn

from data import read_index
from logbank import HOP, N_BINS, LogBank
from midi_features import N_FEATURES, clip_events, collate_events, features_torch, load_performance
from model import ComplexGatedBlock
from precompute_spec import dequantize

SR = 16000
FRAME_SR = SR // HOP
DB_PER_UNIT = 3 * 10 / math.log(10)        # normalized log power -> dB


def _year_table(meta="data/midi_only/maestro-v3.0.0/maestro-v3.0.0.csv", root="data/maestro16k"):
    """Recording year of every MAESTRO id (index.csv rows are in the metadata's order)."""
    import csv
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, root, "index.csv")) as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(here, meta)) as f:
        meta_rows = list(csv.DictReader(f))
    assert len(rows) == len(meta_rows) and all(a["title"] == b["canonical_title"] for a, b in zip(rows, meta_rows))
    return {a["id"]: b["year"] for a, b in zip(rows, meta_rows)}


YEAR_OF = _year_table()
YEARS = sorted(set(YEAR_OF.values()))


class SpecNet(nn.Module):
    def __init__(self, n_in=N_FEATURES, C=384, N=384, H=1152, n_blocks=6, n_out=N_BINS,
                 checkpoint=True, years=()):
        super().__init__()
        self.checkpoint, self.N = checkpoint, N
        self.stem = nn.Linear(n_in, C)
        # Recording year (piano, hall, microphones): a learned vector added to the
        # stem output. Zero at the start, so it can be grafted onto a trained model.
        self.years = list(years)
        if self.years:
            self.year_emb = nn.Embedding(len(self.years), C)
            nn.init.zeros_(self.year_emb.weight)
        self.blocks = nn.ModuleList(
            ComplexGatedBlock(C, N, H, FRAME_SR, resonators_per_key=0, fader_tau=(0.01, 20.0))
            for _ in range(n_blocks))
        self.norm = nn.RMSNorm(C)
        self.out = nn.Linear(C, n_out)

    def initial_state(self, B, dev):
        return [torch.zeros(B, self.N, dtype=torch.complex64, device=dev) for _ in self.blocks]

    def year_index(self, year):
        return self.years.index(str(year))

    def forward(self, feats, states=None, year=None):
        """year: LongTensor [B] of indices into self.years (None: no year vector)."""
        if states is None:
            states = self.initial_state(feats.shape[0], feats.device)
        x, new = self.stem(feats), []
        if year is not None and self.years:
            x = x + self.year_emb(year)[:, None].to(x.dtype)
        for blk, h0 in zip(self.blocks, states):
            if self.checkpoint and torch.is_grad_enabled():
                x, h = torch.utils.checkpoint.checkpoint(blk, x, h0, use_reentrant=False)
            else:
                x, h = blk(x, h0)
            new.append(h)
        return self.out(self.norm(x)).float(), new


def build_stage1(config, checkpoint=True):
    """SpecNet (all keys mixed) or KeyNet (per key, no cross-talk), from a saved config."""
    cfg = dict(config)
    arch = cfg.pop("arch", "specnet")
    if arch == "keynet":
        from keynet import KeyNet
        return KeyNet(**cfg, checkpoint=checkpoint)
    if arch == "keynet2":
        from keynet2 import KeyNet2
        return KeyNet2(**cfg, checkpoint=checkpoint)
    if arch == "keynet_osc":
        from keynet_osc import KeyNetOsc
        return KeyNetOsc(**cfg, checkpoint=checkpoint)
    return SpecNet(**cfg, checkpoint=checkpoint)


def use_data(root):
    """Set the frame rate from a data folder: 16 kHz mono (5 ms) or 48 kHz stereo (2 ms frames)."""
    global FRAME_SR
    sr = int(read_index(root, "validation")[0]["sr"])
    FRAME_SR = 500 if sr == 48000 else SR // HOP
    return sr


def frame_features(ev, n, dev):
    """MIDI features for frames 0..n-1 of each clip: the state at the end of the
    frame (time (i+1) * 5 ms), so a note that starts inside a frame is seen."""
    return features_torch({k: v.to(dev) for k, v in ev.items()}, n, FRAME_SR, offset=1)


def add_year(label):
    """A recording outside MAESTRO (e.g. "3000" = SMD) becomes one more "year" (after the MAESTRO ones)."""
    if label not in YEARS:
        YEARS.append(label)


class SpecCorpus:
    def __init__(self, root, split, workers=16, label=None):
        self.root, self.rows = root, read_index(root, split)
        self.year = [label] * len(self.rows) if label else [YEAR_OF[r["id"]] for r in self.rows]
        self.spec = [np.load(os.path.join(root, "spec", r["id"] + ".npy"), mmap_mode="r")
                     for r in self.rows]
        self.n_frames = np.array([len(s) for s in self.spec])
        paths = [os.path.join(root, "midi", r["id"] + ".midi") for r in self.rows]
        with Pool(workers) as pool:
            self.perf = pool.map(load_performance, paths, chunksize=4)
        print(f"{split}: {len(self.rows)} files, {self.n_frames.sum() / FRAME_SR / 3600:.1f} h", flush=True)

    def clip(self, i, k0, n):
        t0, t1 = k0 / FRAME_SR, (k0 + n + 1) / FRAME_SR
        return dict(ev=clip_events(self.perf[i], t0, t1),
                    spec=dequantize(np.asarray(self.spec[i][k0:k0 + n])), year=YEARS.index(self.year[i]))

    def random_clip(self, rng, n):
        w = np.maximum(self.n_frames - n, 0)
        i = rng.choices(range(len(self.rows)), w)[0]
        return self.clip(i, rng.randrange(0, self.n_frames[i] - n), n)


def collate(items):
    return dict(ev={k: torch.from_numpy(v) for k, v in collate_events([x["ev"] for x in items]).items()},
                spec=torch.from_numpy(np.stack([x["spec"] for x in items])),
                year=torch.tensor([x["year"] for x in items]))


BAND = 24          # bins per energy band (one octave)


def band_energy(x):
    """Normalized log power [..., N_BINS] -> log energy of each octave band
    (and of the whole frame), in the same normalized units."""
    p = 3.0 * x.float()                                    # natural log of power, up to a constant
    n = x.shape[-1] // BAND * BAND
    bands = torch.logsumexp(p[..., :n].unflatten(-1, (-1, BAND)), -1)
    total = torch.logsumexp(p, -1, keepdim=True)
    return torch.cat([bands, total], -1) / 3.0


def window_energy(x, win):
    """Normalized log power [B, T, ..., bins] -> log energy per octave band (and total), summed over
    the frames of non-overlapping windows of `win` frames: [B, T // win, ..., bands + 1]."""
    e = 3.0 * band_energy(x)                               # natural log of band power per frame
    T = e.shape[1] // win * win
    return torch.logsumexp(e[:, :T].unflatten(1, (-1, win)), 2) / 3.0


def peak_loss(p, t):
    """|error| weighted toward what is loud in the target: weight = target amplitude relative to the loudest
    bin of the clip and channel (e^{1.5 (t - max)}; 20 dB down -> 0.1). Puts the effort on audible partials
    (bass fundamentals included) and on loud passages (dynamics) instead of on the typical level of every bin."""
    w = torch.exp(1.5 * (t - t.amax(dim=(1, 3), keepdim=True))).detach()
    return (w * (p - t).abs()).sum() / w.sum()


def spec_loss(net, batch, n_burn, dev, w_energy=0.0, parts=False, w_energy_win=0.0, energy_win=20, w_peak=0.0):
    """Mean |error| in normalized units over the frames after n_burn, plus
    w_energy * mean |error| of the octave-band energies. Per-bin L1 aims at the
    typical level of each bin; loudness is set by the peaks, so the band
    energies (sums before the log) keep the overall level right."""
    target = batch["spec"].to(dev, non_blocking=True)
    feats = frame_features(batch["ev"], target.shape[1], dev)
    year = batch["year"].to(dev) if net.years else None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred, _ = net(feats, None, year)
    p, t = pred[:, n_burn:], target[:, n_burn:]
    l_bin = (p - t).abs().mean()
    l_energy = (band_energy(p) - band_energy(t)).abs().mean()
    if parts:
        return l_bin, l_energy
    loss = l_bin + w_energy * l_energy
    if w_peak:
        loss = loss + w_peak * peak_loss(p.float(), t.float())
    if w_energy_win:          # energy over windows: credit for the right burst energy even if a frame off
        loss = loss + w_energy_win * (window_energy(p, energy_win) - window_energy(t, energy_win)).abs().mean()
    return loss


def _pt(net, batch, n_burn, dev):
    """Prediction and target after the burn-in (for validation metrics)."""
    target = batch["spec"].to(dev, non_blocking=True)
    feats = frame_features(batch["ev"], target.shape[1], dev)
    year = batch["year"].to(dev) if net.years else None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred, _ = net(feats, None, year)
    return pred[:, n_burn:].float(), target[:, n_burn:].float()


# ----------------------------------------------------------------------------
# Whole chain: MIDI -> frames -> audio
# ----------------------------------------------------------------------------

def load_vocoder(path, dev="cuda"):
    from gan import Vocoder
    ck = torch.load(path, map_location=dev)
    G = Vocoder(**ck["config"], checkpoint=False).to(dev).eval()
    G.load_state_dict(ck["ema"])
    return G


@torch.no_grad()
def vocode(G, frames, noise_seed=0, chunk=400):
    """frames [B, F, N_BINS] normalized -> audio [B, F*HOP] (chunked, states carried)."""
    gen = torch.Generator(device=frames.device).manual_seed(noise_seed)
    states, out = None, []
    for s in range(0, frames.shape[1], chunk):
        f = frames[:, s:s + chunk]
        noise = torch.randn(f.shape[0], f.shape[1] * HOP, G.n_noise, device=f.device, generator=gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y, states = G(f, noise, states)
        out.append(y.float())
    return torch.cat(out, 1)


@torch.no_grad()
def predict_frames(net, perf, k0, n, dev="cuda", chunk=6000, year=None):
    """Stage-1 frames k0 .. k0+n-1 of a performance (states carried over chunks).
    year: e.g. "2011" (None: no year vector)."""
    states, out = net.initial_state(1, dev), []
    yi = None
    if year is not None and net.years:
        yi = torch.tensor([net.year_index(year)], device=dev)
    for s in range(k0, k0 + n, chunk):
        m = min(chunk, k0 + n - s)
        ev = collate_events([clip_events(perf, s / FRAME_SR, (s + m + 1) / FRAME_SR)])
        feats = frame_features({k: torch.from_numpy(v) for k, v in ev.items()}, m, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p, states = net(feats, states, yi)
        out.append(p)
    return torch.cat(out, 1)


EVAL_FILES, EVAL_START, EVAL_SECONDS = [0, 20, 60, 100], 30, 3
EVAL_MIDI_BURN, EVAL_VOC_BURN = 10, 2      # seconds of stage-1 and vocoder warm-up


@torch.no_grad()
def chain_eval(net, G, val, bank, out_dir):
    """MIDI -> stage 1 -> vocoder on the 4 fixed clips; scores like eval_free.py."""
    from compare import corr
    from data import Corpus
    from scipy.signal import welch
    import soundfile as sf
    os.makedirs(out_dir, exist_ok=True)
    audio_corpus = Corpus(val.root, "validation", preload=False)
    m = {"corr": [], "db_err": [], "spec_db_err": [], "hiss": []}
    for f in EVAL_FILES:
        k_start = EVAL_START * FRAME_SR
        k0 = k_start - EVAL_MIDI_BURN * FRAME_SR
        n = (EVAL_MIDI_BURN + EVAL_SECONDS) * FRAME_SR
        pred = predict_frames(net, val.perf[f], k0, n, year=val.year[f])  # [1, n, bins]
        real_frames = torch.from_numpy(dequantize(np.asarray(val.spec[f][k_start:k_start + EVAL_SECONDS * FRAME_SR]))).cuda()
        m["spec_db_err"].append((pred[0, -EVAL_SECONDS * FRAME_SR:] - real_frames).abs().mean().item() * DB_PER_UNIT)
        kv = (EVAL_MIDI_BURN - EVAL_VOC_BURN) * FRAME_SR
        y = vocode(G, pred[:, kv:], noise_seed=f)[:, EVAL_VOC_BURN * SR:].clamp(-1, 1)
        sf.write(os.path.join(out_dir, f"chain_f{f}.wav"), y[0].cpu().numpy(), SR)
        a = audio_corpus.audio(f)
        real = torch.from_numpy(a[EVAL_START * SR:(EVAL_START + EVAL_SECONDS) * SR].astype(np.float32) / 32768).cuda()[None]
        pre = torch.from_numpy(a[(EVAL_START - 1) * SR:EVAL_START * SR].astype(np.float32) / 32768).cuda()[None]
        R = bank.frames(torch.cat([pre, real], 1))[0, SR // HOP:].cpu().numpy()
        Gf = bank.frames(torch.cat([pre, y], 1))[0, SR // HOP:].cpu().numpy()
        m["corr"].append(corr(Gf, R))
        m["db_err"].append(np.abs(Gf - R).mean() * 10 / np.log(10))
        g, r = y[0].cpu().numpy(), real[0].cpu().numpy()
        fr_, pr = welch(r, SR, nperseg=2048)
        _, pg = welch(g, SR, nperseg=2048)
        band = (fr_ >= 3000) & (fr_ < 8000)
        m["hiss"].append(10 * np.log10(pg[band].sum() / max(pr[band].sum(), 1e-20)))
    return {k: float(np.mean(v)) for k, v in m.items()}


# ----------------------------------------------------------------------------

def train(args):
    dev = "cuda"
    data_sr = use_data(args.data)
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    train_set, val_set = SpecCorpus(args.data, args.train_split), SpecCorpus(args.data, "validation")
    extra_train = extra_val = None
    if args.extra_data:                       # another dataset as one more "year", drawn with probability extra_weight
        add_year(args.extra_label)
        extra_train = SpecCorpus(args.extra_data, "train", label=args.extra_label)
        extra_val = SpecCorpus(args.extra_data, "validation", label=args.extra_label)
    if args.arch in ("keynet", "keynet2", "keynet_osc"):
        config = dict(arch=args.arch, C=args.C, N=args.C, H=2 * args.C, n_blocks=args.blocks)
        if data_sr == 48000:
            from logbank import BANK48
            config |= dict(frame_sr=FRAME_SR, n_bins=BANK48["n_bins"], n_ch=2)
        if args.arch == "keynet_osc" and args.room:
            config["room"] = True
    else:
        config = dict(C=args.C, N=args.C, H=3 * args.C, n_blocks=args.blocks)
    if args.years or args.arch != "specnet":      # KeyNet(2): year vectors from the start
        config["years"] = YEARS
    graft_years = args.years and args.arch == "specnet"
    net = build_stage1(config).to(dev)
    named = [(n, p) for n, p in net.named_parameters() if not n.startswith("year_emb")]
    keep = getattr(net, "NO_DECAY", ())             # physical parameters (KeyNet2): no weight decay
    decay = [p for n, p in named if p.ndim >= 2 and n not in keep]
    no_decay = [p for n, p in named if p.ndim < 2 or n in keep]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=args.wd), dict(params=no_decay, weight_decay=0.0)],
                            lr=args.lr, betas=(0.9, 0.95), fused=True)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    ema.checkpoint = False
    step, best, grafted = 0, float("inf"), False
    if args.init and not os.path.exists(ckpt_path):      # fine-tune: weights only, new parameters start at zero
        ck0 = torch.load(args.init, map_location=dev, weights_only=False)
        sd0, own = ck0["ema"], net.state_dict()
        for k, v in list(sd0.items()):        # graft new years: rows of the old years kept, new rows added
            if k in own and v.shape != own[k].shape and v.shape[1:] == own[k].shape[1:] and v.shape[0] < own[k].shape[0]:
                new = own[k].clone()
                new[:v.shape[0]] = v
                if k in dict(net.named_parameters()) and not k.startswith("room_"):
                    new[v.shape[0]:] = v.mean(0)     # learned per-year values: start from the average year
                sd0[k] = new                          # buffers and the room: the new year's own measured start
                print(f"grafted {k}: {tuple(v.shape)} -> {tuple(new.shape)}", flush=True)
        missing, unexpected = net.load_state_dict(sd0, strict=False)
        ema.load_state_dict(net.state_dict())
        print(f"initialized from {args.init} (step {ck0['step']}); new: {missing}; dropped: {unexpected}", flush=True)
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        grafted = graft_years and "year_emb.weight" not in ck["model"]
        net.load_state_dict(ck["model"], strict=not grafted)
        ema.load_state_dict(ck["ema"], strict=not grafted)
        if not graft_years or grafted:
            opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        print(f"resumed at step {step}" + (" (year vectors grafted on, starting at zero)" if grafted else ""))
        if grafted:
            best = float("inf")
    if graft_years:  # own group, no weight decay (decay would pull rare years to zero)
        opt.add_param_group(dict(params=[net.year_emb.weight], weight_decay=0.0, lr=args.lr))
        if os.path.exists(ckpt_path) and not grafted:
            opt.load_state_dict(ck["opt"])
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args) | dict(config=config), f, indent=1)
    print(f"params {sum(p.numel() for p in net.parameters()):,}", flush=True)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        p = min(1.0, (s - args.warmup) / max(1, args.steps - args.warmup))
        return args.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p)))

    def save(path):
        torch.save(dict(model=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                        step=step, best=best, config=config), path + ".tmp")
        os.replace(path + ".tmp", path)

    n, n_burn = int(args.len * FRAME_SR), int(args.burn * FRAME_SR)
    vrng = random.Random(1234)
    val = [collate([val_set.random_clip(vrng, n) for _ in range(args.batch)])
           for _ in range(args.val_clips // args.batch)]
    val_x = [collate([extra_val.random_clip(vrng, n) for _ in range(args.batch)])
             for _ in range(max(1, args.val_clips // args.batch // 2))] if extra_val else []
    G = load_vocoder(args.vocoder) if args.vocoder else None
    bank = LogBank(SR).to(dev)
    log = open(os.path.join(args.out, "log.csv"), "a", newline="")
    logw = csv.writer(log)
    rng = random.Random(step)
    # clips are read ahead in threads (the 48 kHz spectrograms sit on a spinning disk)
    import queue, threading
    from concurrent.futures import ThreadPoolExecutor
    bq = queue.Queue(maxsize=6)

    def producer():
        with ThreadPoolExecutor(8) as ex:
            while True:
                picks = []
                for _ in range(args.batch):
                    ds = extra_train if (extra_train is not None and rng.random() < args.extra_weight) else train_set
                    w_ = np.maximum(ds.n_frames - n, 0)
                    i_ = rng.choices(range(len(ds.rows)), w_)[0]
                    picks.append((ds, i_, rng.randrange(0, ds.n_frames[i_] - n)))
                bq.put(collate(list(ex.map(lambda p: p[0].clip(p[1], p[2], n), picks))))

    threading.Thread(target=producer, daemon=True).start()
    t0, acc = time.time(), []
    while step < args.steps:
        batch = bq.get()
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        loss = spec_loss(net, batch, n_burn, dev, w_energy=args.w_energy, w_energy_win=args.w_energy_win, w_peak=args.w_peak,
                         energy_win=args.energy_win)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip).item()
        opt.step()
        step += 1
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - args.ema)
        acc.append(loss.item())
        if step % args.log_every == 0:
            l = np.mean(acc) * DB_PER_UNIT
            print(f"step {step:7d}  train {l:.3f} dB  gnorm {gnorm:.2f}  lr {lr_at(step):.2e}  "
                  f"{args.log_every / (time.time() - t0):.2f} steps/s", flush=True)
            logw.writerow([step, "train_db", f"{l:.4f}"]); log.flush()
            t0, acc = time.time(), []
        if step % args.val_every == 0 or step == args.steps:
            with torch.no_grad():
                vp = [spec_loss(ema, b, n_burn, dev, parts=True) for b in val]
                vpk = np.mean([peak_loss(*_pt(ema, b, n_burn, dev)).item() for b in val]) * DB_PER_UNIT
                v = np.mean([a.item() for a, _ in vp]) * DB_PER_UNIT
                ve = np.mean([e.item() for _, e in vp]) * DB_PER_UNIT
            line = f"step {step:7d}  VALIDATION spectrogram err {v:.3f} dB, band energy err {ve:.2f} dB, loud-part err {vpk:.2f} dB"
            if val_x:
                with torch.no_grad():
                    vx = np.mean([spec_loss(ema, b, n_burn, dev).item() for b in val_x]) * DB_PER_UNIT
                line += f"  | {args.extra_label} spectrogram err {vx:.3f} dB"
                logw.writerow([step, "val_extra_db", f"{vx:.4f}"])
            logw.writerow([step, "val_db", f"{v:.4f}"])
            if G is not None:
                r = chain_eval(ema, G, val_set, bank, os.path.join(args.out, "samples", f"s{step}"))
                line += (f"  chain: spec err {r['spec_db_err']:.2f} dB, audio corr {r['corr']:+.3f}, "
                         f"audio dB err {r['db_err']:.2f}, hiss {r['hiss']:+.1f} dB")
                for k, val_ in r.items():
                    logw.writerow([step, "chain_" + k, f"{val_:.4f}"])
            print(line, flush=True); log.flush()
            print(f"step {step:7d}  peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
            if v < best:
                best = float(v)
                save(os.path.join(args.out, "best.pt"))
            save(ckpt_path)
            t0 = time.time()


def render(args):
    """Whole chain on a MIDI file: stage 1 -> vocoder -> wav."""
    import soundfile as sf
    ck = torch.load(args.stage1, map_location="cuda", weights_only=False)
    net = build_stage1(ck["config"], checkpoint=False).cuda().eval()
    net.load_state_dict(ck["ema"])
    G = load_vocoder(args.vocoder)
    perf = load_performance(args.midi)
    n = int((min(perf.duration, args.seconds or 1e9) + 2.0) * FRAME_SR)    # +2 s for the tail
    frames = predict_frames(net, perf, 0, n, year=args.year)
    y = vocode(G, frames, noise_seed=args.seed).clamp(-1, 1)
    sf.write(args.out, y[0].cpu().numpy(), SR)
    print(f"wrote {args.out}: {y.shape[1] / SR:.1f} s")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="data/maestro16k")
    t.add_argument("--out", required=True)
    t.add_argument("--vocoder", help="vocoder checkpoint, for the whole-chain evaluation")
    t.add_argument("--train-split", default="train", help=argparse.SUPPRESS)
    t.add_argument("--steps", type=int, default=100_000)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--len", type=float, default=8.0, help="seconds per clip")
    t.add_argument("--w-peak", type=float, default=0.0, help="weight of the loudness-weighted error (peak_loss)")
    t.add_argument("--extra-data", help="another dataset (same layout, e.g. data/smd48) trained as one more year")
    t.add_argument("--extra-label", default="3000", help="its year label (3000 = SMD)")
    t.add_argument("--extra-weight", type=float, default=0.2, help="share of training clips drawn from it")
    t.add_argument("--burn", type=float, default=2.0, help="seconds at the start of a clip without loss")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--w-energy", type=float, default=0.0, help="weight of the octave-band energy loss")
    t.add_argument("--years", action="store_true", help="learn a vector per recording year (grafted at zero)")
    t.add_argument("--warmup", type=int, default=1000)
    t.add_argument("--init", help="checkpoint to start from (weights only; fine-tuning)")
    t.add_argument("--w-energy-win", type=float, default=0.0, help="weight of the band-energy loss over windows")
    t.add_argument("--room", action="store_true", help="KeyNetOsc: predict the dry sound and learn a per-year hall tail")
    t.add_argument("--energy-win", type=int, default=20, help="frames per window for --w-energy-win (20 = 40 ms at 2 ms)")
    t.add_argument("--wd", type=float, default=0.01)
    t.add_argument("--clip", type=float, default=5.0)
    t.add_argument("--ema", type=float, default=0.999)
    t.add_argument("--arch", choices=("specnet", "keynet", "keynet2", "keynet_osc"), default="specnet")
    t.add_argument("--C", type=int, default=384)
    t.add_argument("--blocks", type=int, default=6)
    t.add_argument("--log-every", type=int, default=100)
    t.add_argument("--val-every", type=int, default=2000)
    t.add_argument("--val-clips", type=int, default=128)
    r = sub.add_parser("render")
    r.add_argument("stage1"); r.add_argument("vocoder"); r.add_argument("midi"); r.add_argument("out")
    r.add_argument("--seconds", type=float, default=0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--year", help="recording year whose sound to imitate, e.g. 2011")
    args = ap.parse_args()
    train(args) if args.cmd == "train" else render(args)


if __name__ == "__main__":
    main()
