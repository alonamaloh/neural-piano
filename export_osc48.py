"""Export the oscillator chain (KeyNetOsc + oscillators + residual vocoder) for cpp/osc48.cpp.

    python3 export_osc48.py --stage1 runs/s1_osc_03/ckpt_10000.pt --resid runs/res48_02/ckpt.pt \
        --year 2011 --out-dir cpp/models48 [--midi song.midi] [--check]

Files (little-endian; int32 header fields; float32 arrays, each preceded by its int32 length):
  ko.bin      KOS1  KeyNetOsc, with the year folded in (key + year vectors into the stem bias,
                    EQ, per-year L/R balance, tuning, stereo phase table)
  res.bin     RES1  residual vocoder (gan48.Vocoder48) + PQMF synthesis filter
  events.bin  EVT1  MIDI events (with --midi)
  check.bin   CKO1  PyTorch float32 references (with --check): MIDI features, KeyNetOsc frames,
                    partial powers, residual frames; the residual vocoder's audio for given noise
                    (causal PQMF); the oscillators' audio (numpy, float64; see oscillators_ref)
"""
import argparse
import math
import os
import struct

import numpy as np
import torch

from export_chain import pad_rows, perf_events, write_block, write_events
from export_cpp import write_tensor
from midi_features import load_performance

ROOT = os.path.dirname(os.path.abspath(__file__))
TAPS = 24                  # bins of the bank's response kept per partial (the rest is below -50 dB)


def export_ko(ck, path, year):
    """All recording years go into the file (KOS2); `year` only picks the one used for the check."""
    from keynet import KEY_IN, N_KNOCK
    from keynet_osc import KeyNetOsc, NOISE_LO, NOISE_HI, N_NOISE
    cfg = ck["config"]
    net = KeyNetOsc(**{k: v for k, v in cfg.items() if k != "arch"}, checkpoint=False)
    net.load_state_dict(ck["ema"], strict=False)
    sd = {k: v.float() for k, v in net.state_dict().items()}
    yi = net.year_index(year)
    ny = len(net.years)
    C, N, H, nb, P, nc = net.C, net.N, cfg.get("H", 2 * net.C), net.n_bins, net.P, net.n_ch
    emb = sd["key_emb.weight"].shape[1]
    W, b = sd["stem.weight"], sd["stem.bias"]
    bias = torch.stack([torch.cat([sd["key_emb.weight"], sd["year_in.weight"][y].expand(88, emb)], 1) @ W[:, KEY_IN:].T + b
                        for y in range(ny)])                                        # [ny, 88, C]
    w_out, b_out = pad_rows(sd["out.weight"], sd["out.bias"], mult=16)
    wb, bb = pad_rows(sd["body_out.weight"], sd["body_out.bias"], mult=16)
    with torch.no_grad():
        f_pool = net.partial_freqs()                                   # [88, P], for the bins
        f_year = net.partial_freqs(torch.arange(ny))                   # [ny, 88, P], for the oscillators
        valid = (f_pool < 20000.0).float()
        R = net.response(f_pool) * valid[..., None]                    # [88, P, nb]
        pos = (24 * torch.log2(f_pool / 27.5)).clamp(0, nb - 1.001)
        i0 = pos.floor(); w = pos - i0
        il = i0.long()
        start = (R.argmax(-1) - TAPS // 2).clamp(0, nb - TAPS)          # [88, P]
        Rb = torch.gather(R, 2, start[..., None] + torch.arange(TAPS))  # [88, P, TAPS]
        gain = torch.exp(sd["pan"][None, :, None, :] + sd["pan_p"][None] + sd["pan_year"][:, :, None, :])  # [ny, 88, P, nc]
        # the year's EQ at each partial's frequency (as KeyNetOsc's parts output)
        eqa = sd["eq.weight"].view(ny, nc, nb)
        eq_p = eqa[..., il] * (1 - w) + eqa[..., (il + 1).clamp(max=nb - 1)] * w                  # [ny, nc, 88, P]
        gain = gain * torch.exp(3.0 * eq_p).permute(0, 2, 3, 1)
        g = torch.sigmoid(sd["sym_gain"]) * valid
        a_free = torch.exp(-1.0 / (torch.exp(sd["log_tau_free"]) * net.frame_sr))
        kspec = torch.exp(3.0 * sd["knock"]).sum(0)                    # [J, nb]
        il = i0.long()
        kp = kspec[:, il] * (1 - w) + kspec[:, (il + 1).clamp(max=nb - 1)] * w   # [J, 88, P]
    sp = np.load(os.path.join(ROOT, "data/tuning/stereo_phase.npz"))
    dph = np.stack([sp["phase"][[str(y) for y in sp["years"]].index(str(y))][:, :P] for y in net.years])   # [ny, 88, P]
    if ck.get("average_years"):        # "generic piano": every year's stereo phase = the circular mean over the years
        dph[:] = np.angle(np.exp(1j * dph).mean(0))[None]
    with open(path, "wb") as f:
        f.write(b"KOS2")
        f.write(struct.pack("<i", ny)); f.write(struct.pack(f"<{ny}i", *[int(y) for y in net.years]))
        f.write(struct.pack("<13i", C, N, H, net.blocks.__len__(), net.Cb, len(net.body_blocks), nb, nc, P,
                            N_NOISE, NOISE_LO, NOISE_HI, N_KNOCK))
        f.write(struct.pack("<2f", float(net.frame_sr), float(net.sr)))
        write_tensor(f, W[:, :KEY_IN].contiguous()); write_tensor(f, torch.zeros(C)); write_tensor(f, bias)
        for i in range(len(net.blocks)):
            write_block(f, sd, f"blocks.{i}.")
        write_tensor(f, sd["norm.weight"]); write_tensor(f, w_out); write_tensor(f, b_out)
        write_tensor(f, sd["noise_interp"])                                       # [N_NOISE, NREL]
        write_tensor(f, sd["body_stem.weight"]); write_tensor(f, sd["body_stem.bias"])
        for i in range(len(net.body_blocks)):
            write_block(f, sd, f"body_blocks.{i}.")
        write_tensor(f, sd["body_norm.weight"]); write_tensor(f, wb); write_tensor(f, bb)
        write_tensor(f, torch.exp(3.0 * sd["knock"]))                              # [nc, J, nb]
        write_tensor(f, torch.exp(3.0 * sd["floor"]))                              # [nc, nb]
        write_tensor(f, sd["eq.weight"])                                           # [ny, nc * nb]
        write_tensor(f, valid); write_tensor(f, i0); write_tensor(f, w)            # [88, P]
        write_tensor(f, start.float()); write_tensor(f, Rb)                        # [88, P], [88, P, TAPS]
        write_tensor(f, g); write_tensor(f, a_free)
        write_tensor(f, sd["log_tau_free"]); write_tensor(f, sd["log_tau_damp"])
        write_tensor(f, torch.tensor([sd["ped_c"].item(), math.exp(sd["ped_logw"].item())]))
        write_tensor(f, gain); write_tensor(f, kp)                                 # [88, P, nc], [J, 88, P]
        write_tensor(f, f_year); write_tensor(f, torch.tensor(dph, dtype=torch.float32))
        if getattr(net, "room", False):
            # optional section: the learned hall tail per year, channel and partial (room_render.py / Engine wet bank)
            from room_render import partial_room
            with torch.no_grad():
                ra, rg = [], []
                for y in range(ny):
                    a, g_ = net.room_params(torch.tensor([y]), 1, "cpu")               # [1, nc, nb]
                    pa, pg = partial_room(a, g_, f_year[y][None])                       # [1, nc, 88, P]
                    ra.append(pa[0]); rg.append(pg[0])
            f.write(b"ROOM")
            write_tensor(f, torch.stack(ra).contiguous()); write_tensor(f, torch.stack(rg).contiguous())   # [ny, nc, 88, P]
            # the hall tail of the NOISE (thud, action noise): per bank bin a, g [ny, nc, nb], and the band-noise calibration
            nt = np.load(os.path.join(ROOT, "data/tuning/noise_tail_norm.npz"))
            with torch.no_grad():
                ab, gb = zip(*[net.room_params(torch.tensor([y]), 1, "cpu") for y in range(ny)])
            f.write(b"ROMB")
            write_tensor(f, torch.cat(ab).contiguous()); write_tensor(f, torch.cat(gb).contiguous())                  # [ny, nc, nb]
            write_tensor(f, torch.tensor(nt["band_of_bin"], dtype=torch.float32))                                     # [nb]
            write_tensor(f, torch.tensor(nt["c_band"], dtype=torch.float32))                                          # [NB]
    return net, yi


def export_res(ck, path):
    from pqmf import PQMF
    sd, c = {k: v.float().cpu() for k, v in ck["ema"].items()}, ck["config"]
    n_cond = sd["frame_stem.weight"].shape[1]
    Ns = sd["sample_blocks.0.theta_base"].shape[0]; Nf = sd["frame_blocks.0.theta_base"].shape[0]
    Hs = sd["sample_blocks.0.mlp_out.weight"].shape[1]; Hf = sd["frame_blocks.0.mlp_out.weight"].shape[1]
    Cs, Cf = sd["up.weight"].shape[0], sd["up.weight"].shape[1]
    nf = len({k.split(".")[1] for k in sd if k.startswith("frame_blocks.")})
    ns = len({k.split(".")[1] for k in sd if k.startswith("sample_blocks.")})
    n_out = sd["out.weight"].shape[0]
    w, b = pad_rows(sd["out.weight"], sd["out.bias"], mult=16)
    syn = PQMF().syn[0]                                                          # [M, L], gain M included
    with open(path, "wb") as f:
        f.write(b"RES1")
        f.write(struct.pack("<13i", Cf, Nf, Hf, nf, Cs, Ns, Hs, ns, sd["noise_in.weight"].shape[1], 32, n_cond,
                            n_out, syn.shape[1]))
        write_tensor(f, sd["frame_stem.weight"]); write_tensor(f, sd["frame_stem.bias"])
        for i in range(nf):
            write_block(f, sd, f"frame_blocks.{i}.")
        write_tensor(f, sd["frame_norm.weight"])
        write_tensor(f, sd["up.weight"]); write_tensor(f, sd["up.bias"])
        write_tensor(f, sd["noise_in.weight"]); write_tensor(f, sd["noise_in.bias"])
        for i in range(ns):
            write_block(f, sd, f"sample_blocks.{i}.")
        write_tensor(f, sd["out_norm.weight"]); write_tensor(f, w); write_tensor(f, b)
        write_tensor(f, syn)


def export_res2(ck, path):
    """Two-branch residual (train_resid2.py checkpoint) -> RES2: the mechanical branch in the RES1
    layout, then its gate, then the ambient branch (MLP + band-noise filters)."""
    from pqmf import PQMF
    from resid2 import band_filters, N_BANDS, AmbientBranch
    sm = {k: v.float().cpu() for k, v in ck["ema_mech"].items()}
    sa = {k: v.float().cpu() for k, v in ck["ema_amb"].items()}
    sd = {k[len("voc."):]: v for k, v in sm.items() if k.startswith("voc.")}
    n_cond = sd["frame_stem.weight"].shape[1]
    Ns = sd["sample_blocks.0.theta_base"].shape[0]; Nf = sd["frame_blocks.0.theta_base"].shape[0]
    Hs = sd["sample_blocks.0.mlp_out.weight"].shape[1]; Hf = sd["frame_blocks.0.mlp_out.weight"].shape[1]
    Cs, Cf = sd["up.weight"].shape[0], sd["up.weight"].shape[1]
    nf = len({k.split(".")[1] for k in sd if k.startswith("frame_blocks.")})
    ns = len({k.split(".")[1] for k in sd if k.startswith("sample_blocks.")})
    n_out = sd["out.weight"].shape[0]
    w, b = pad_rows(sd["out.weight"], sd["out.bias"], mult=16)
    syn = PQMF().syn[0]
    amb = AmbientBranch()
    sos = np.stack([np.asarray(x, np.float64) for x in band_filters()])                     # [NB, 2, 6]
    with open(path, "wb") as f:
        f.write(b"RES2")
        f.write(struct.pack("<13i", Cf, Nf, Hf, nf, Cs, Ns, Hs, ns, sd["noise_in.weight"].shape[1], 32, n_cond, n_out, syn.shape[1]))
        write_tensor(f, sd["frame_stem.weight"]); write_tensor(f, sd["frame_stem.bias"])
        for i in range(nf):
            write_block(f, sd, f"frame_blocks.{i}.")
        write_tensor(f, sd["frame_norm.weight"])
        write_tensor(f, sd["up.weight"]); write_tensor(f, sd["up.bias"])
        write_tensor(f, sd["noise_in.weight"]); write_tensor(f, sd["noise_in.bias"])
        for i in range(ns):
            write_block(f, sd, f"sample_blocks.{i}.")
        write_tensor(f, sd["out_norm.weight"]); write_tensor(f, w); write_tensor(f, b)
        write_tensor(f, syn)
        f.write(struct.pack("<2f", sm["gate_a"].item(), sm["gate_b"].item()))
        C = sa["inp.weight"].shape[0]
        f.write(struct.pack("<4i", sa["inp.weight"].shape[1], C, N_BANDS, amb.n_oct))
        f.write(struct.pack("<f", amb.a))
        write_tensor(f, sa["inp.weight"]); write_tensor(f, sa["inp.bias"])
        write_tensor(f, sa["mlp.1.weight"]); write_tensor(f, sa["mlp.1.bias"])
        write_tensor(f, sa["mlp.3.weight"]); write_tensor(f, sa["mlp.3.bias"])
        write_tensor(f, torch.tensor(sos.reshape(-1), dtype=torch.float32))
        if "mech_comp" in ck:                     # optional: hammer-and-key branch turned down for loud input
            c = ck["mech_comp"]
            f.write(b"MCMP"); f.write(struct.pack("<3f", c["e0"], c["e1"], c["db"]))


def oscillators_ref(qc, freqs, dph, sr=48000, hop=96):
    """Reference oscillator renderer, as in cpp/osc48.cpp: qc [n+1, nc, 88, P] (frame -1 first);
    amplitude A = 2 sqrt(q e^-16) ramped linearly over each frame from the previous frame's value;
    phase 0 at sample 0; the right channel's partials shifted by dph. -> [nc, n * hop] float64."""
    A = 2 * np.sqrt(qc.astype(np.float64) * math.exp(-16.0))
    n = (A.shape[0] - 1) * hop
    t = np.arange(n)
    ramp = (np.arange(hop) + 1) / hop
    y = np.zeros((A.shape[1], n))
    for k in range(88):
        for h in range(A.shape[3]):
            if freqs[k, h] >= sr / 2 or A[:, :, k, h].max() <= 0:
                continue
            for c in range(A.shape[1]):
                a = (A[:-1, c, k, h][:, None] + ramp[None] * (A[1:, c, k, h] - A[:-1, c, k, h])[:, None]).ravel()
                y[c] += a * np.cos(2 * np.pi * freqs[k, h] * t / sr + (dph[k, h] if c == 1 else 0.0))
    return y


@torch.no_grad()
def write_check(net, yi, res_ck, perf, path, n_frames=600, start_s=8.0):
    import stage1
    from midi_features import clip_events, collate_events
    from gan48 import Vocoder48
    stage1.use_data(os.path.join(ROOT, "data/maestro48s"))
    fs = stage1.FRAME_SR
    k1 = int(start_s * fs) + n_frames
    ev = collate_events([clip_events(perf, 0.0, (k1 + 1) / fs)])
    feats = stage1.frame_features({k: torch.from_numpy(v) for k, v in ev.items()}, k1, "cpu")
    net = net.eval()
    xo, _, info = net(feats, None, torch.tensor([yi]), parts=True)
    k0 = k1 - n_frames
    resid = info["resid"][0, k0:]
    qc = info["q"][0, k0 - 1:].numpy()                                         # one frame before, for the ramp
    two = "ema_mech" in res_ck
    if two:
        from resid2 import MechBranch, AmbientBranch
        cfg = res_ck["config"]
        G = MechBranch(Cf=cfg["Cf"], Cs=cfg["Cs"]).eval(); G.load_state_dict(res_ck["ema_mech"]); G.voc.checkpoint = False
        Amb = AmbientBranch().eval(); Amb.load_state_dict(res_ck["ema_amb"])
        mech = info["mech"][0, k0:]
        noise = torch.randn(1, n_frames * 32, G.n_noise, generator=torch.Generator().manual_seed(0))
        sub, _ = G(mech[None], noise)
        y_res = G.voc.synth(sub, causal=True)[0]
        # ambient amplitudes from the whole run (its smoothing starts at frame 0, like the C++ engine)
        o, _ = Amb.gains(info["floor"].expand(1, k1, -1, -1), xo)
        amb_A = torch.exp(o[0, k0:])                                                        # [n, 2, NB]
    else:
        G = Vocoder48(**{k: v for k, v in res_ck["config"].items() if k != "cond"}, checkpoint=False).eval()
        G.load_state_dict(res_ck["ema"])
        noise = torch.randn(1, n_frames * 32, G.n_noise, generator=torch.Generator().manual_seed(0))
        sub, _ = G(resid[None], noise)
        y_res = G.synth(sub, causal=True)[0]
    freqs = net.partial_freqs(torch.tensor([yi]))[0].numpy()
    sp = np.load(os.path.join(ROOT, "data/tuning/stereo_phase.npz"))
    dph = sp["phase"][[str(y) for y in sp["years"]].index(net.years[yi])][:, :net.P]
    y_osc = oscillators_ref(qc, freqs, dph)
    with open(path, "wb") as f:
        f.write(b"CKO2" if two else b"CKO1")
        f.write(struct.pack("<ii", n_frames, k0))
        tens = [feats[0, k0:], xo[0, k0:], resid if not two else info["mech"][0, k0:], torch.from_numpy(qc[1:]), noise[0], y_res,
                torch.from_numpy(y_osc).float()]
        if two:
            tens.append(amb_A)
        for t in tens:
            write_tensor(f, t.float().contiguous())
    print(f"check: {n_frames} frames from frame {k0}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--resid", required=True)
    ap.add_argument("--year", required=True)
    ap.add_argument("--out-dir", default="cpp/models48")
    ap.add_argument("--midi")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    ck = torch.load(args.stage1, map_location="cpu", weights_only=False)
    rck = torch.load(args.resid, map_location="cpu", weights_only=False)
    net, yi = export_ko(ck, os.path.join(args.out_dir, "ko.bin"), args.year)
    if "ema_mech" in rck:
        export_res2(rck, os.path.join(args.out_dir, "res.bin"))
    else:
        export_res(rck, os.path.join(args.out_dir, "res.bin"))
    if args.midi:
        perf = load_performance(args.midi)
        write_events(perf_events(perf), os.path.join(args.out_dir, "events.bin"))
        if args.check:
            write_check(net, yi, rck, perf, os.path.join(args.out_dir, "check.bin"))
    print("exported to", args.out_dir)


if __name__ == "__main__":
    main()
