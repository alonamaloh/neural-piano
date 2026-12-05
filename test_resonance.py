"""Resonance tests: things a real piano does through its strings, not its hammers.

    python3 test_resonance.py VOCODER_CKPT STAGE1_CKPT [STAGE1_CKPT ...] [--year 2011]

1. Pedal thud. The sustain pedal alone, pressed fast (0 -> 127 at once) and
   held 2.5 s, vs. pressed slowly (a 0.6 s ramp) vs. nothing. On a real piano
   the fast press shakes the frame and the freed strings ring softly.
2. Sympathetic strings. C4 E4 G4 pressed silently (velocity 1: dampers up, no
   real hammer blow) and held; then C3 E3 G3 loud and short. The high strings
   should keep ringing after the low ones are damped (C4 and G4 are overtones
   of C3; E4 and G4 of E3 and G3's neighbours). Compared with the chord alone
   and with the silent notes alone.

Renders with the C++ chain (cpp/chain16, CPU only) and prints levels. WAVs go
to --out/<stage-1 name>/. KeyNet2 (not in the C++ engine yet) and --torch
render with PyTorch instead (stage1.predict_frames + stage1.vocode), on
--device (default cpu, so it does not compete with training for GPU memory).
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf
import torch
from scipy.signal import stft

from export_chain import export_stage1, export_voc, perf_events, write_events
from midi_features import Performance

SR = 16000
LOW = (27, 31, 34)        # C3 E3 G3 (key index = MIDI note - 21)
HIGH = (39, 43, 46)       # C4 E4 G4
SECONDS = 5.0


def perf(notes=(), sustain=None):
    """notes: (key, on, off, velocity 0..1); sustain: (times, values) or None."""
    on = [[] for _ in range(88)]; off = [[] for _ in range(88)]; vel = [[] for _ in range(88)]
    for k, a, b, v in notes:
        on[k].append(a); off[k].append(b); vel[k].append(v)
    ped = [(np.array([0.0]), np.zeros(1, np.float32)) for _ in range(3)]
    # the chain stops 2 s after the last event: a no-op pedal event keeps every render SECONDS long
    t, v = sustain if sustain is not None else (np.zeros(0), np.zeros(0))
    t, v = np.concatenate([t, [SECONDS - 0.1]]), np.concatenate([v, [v[-1] if len(v) else 0.0]])
    if True:
        ped[0] = (np.concatenate([[0.0], t]), np.concatenate([[0.0], v]).astype(np.float32))
    return Performance([np.array(x) for x in on], [np.array(x) for x in off],
                       [np.array(x, np.float32) for x in vel], ped, SECONDS)


def scenarios():
    ramp_t = 0.5 + np.arange(31) * 0.02                       # 0.6 s ramp in 30 steps
    silent = [(k, 0.3, 4.8, 1 / 127) for k in HIGH]
    chord = [(k, 1.0, 1.25, 100 / 127) for k in LOW]
    return {
        "nothing": perf(),
        "pedal_fast": perf(sustain=(np.array([0.5, 3.0]), np.array([1.0, 0.0]))),
        "pedal_slow": perf(sustain=(np.concatenate([ramp_t, [3.0]]), np.concatenate([np.linspace(1 / 30, 1, 31), [0.0]]))),
        "chord_alone": perf(chord),
        "silent_alone": perf(silent),
        "chord_and_silent": perf(chord + silent),
    }


def render(s1_bin, voc_bin, p, wav, root):
    with tempfile.TemporaryDirectory() as d:
        write_events(perf_events(p), f"{d}/ev.bin")
        subprocess.run([os.path.join(root, "cpp", "chain16"), s1_bin, voc_bin, f"{d}/ev.bin", wav,
                        "--seconds", str(SECONDS)], check=True, capture_output=True)
    y = sf.read(wav)[0]
    return np.pad(y, (0, max(0, int(SECONDS * SR) - len(y))))[:int(SECONDS * SR)]


def render_torch(net, G, p, wav, dev, year):
    from stage1 import FRAME_SR, predict_frames, vocode
    n = int(SECONDS * FRAME_SR)
    y = vocode(G, predict_frames(net, p, 0, n, dev=dev, year=year)).clamp(-1, 1)[0].cpu().numpy()
    sf.write(wav, y, SR)
    return np.pad(y, (0, max(0, int(SECONDS * SR) - len(y))))[:int(SECONDS * SR)]


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-9))


def report(name, ys):
    print(f"\n=== {name}")
    # 1. pedal: broadband RMS level per 0.25 s window
    win = int(0.25 * SR)
    edges = np.arange(0, int(4.0 * SR), win)
    print("  pedal test: RMS level (dBFS) per 0.25 s; pedal goes down at 0.5 s, up at 3.0 s")
    print("   " + " " * 13 + " ".join(f"{e / SR:5.2f}" for e in edges))
    for k in ("nothing", "pedal_slow", "pedal_fast"):
        y = ys[k]
        print(f"   {k:12s} " + " ".join(f"{db(np.sqrt(np.mean(y[e:e + win] ** 2))):5.0f}" for e in edges))
    # 2. sympathetic: level at the high notes' pitches
    f, t, Z = stft(np.stack([ys[k] for k in ("chord_alone", "silent_alone", "chord_and_silent")]),
                   SR, nperseg=4096, noverlap=4096 - 400)
    pitch = lambda k: 440 * 2 ** ((k + 21 - 69) / 12)
    times = np.arange(0.5, 4.6, 0.25)
    cols = [np.argmin(abs(t - s)) for s in times]
    print("  sympathetic test: level (dB) at C4/E4/G4 pitches, summed; low chord struck 1.0 s, released 1.25 s")
    print("   " + " " * 17 + " ".join(f"{s:5.2f}" for s in times))
    lev = {}
    for j, k in enumerate(("chord_alone", "silent_alone", "chord_and_silent")):
        p = sum(np.abs(Z[j, np.argmin(abs(f - pitch(h))) - 1:np.argmin(abs(f - pitch(h))) + 2]).max(0) ** 2 for h in HIGH)
        lev[k] = 10 * np.log10(p + 1e-18)
        print(f"   {k:16s} " + " ".join(f"{lev[k][c]:5.0f}" for c in cols))
    late = [c for c, s in zip(cols, times) if 1.75 <= s <= 3.5]
    both = 10 * np.log10(np.mean(10 ** (lev["chord_and_silent"][late] / 10)))
    sep = 10 * np.log10(np.mean(10 ** (lev["chord_alone"][late] / 10) + 10 ** (lev["silent_alone"][late] / 10)))
    print(f"  1.75-3.5 s: chord+silent {both:.1f} dB vs. sum of the two alone {sep:.1f} dB "
          f"-> extra ringing {both - sep:+.1f} dB (a real piano: clearly positive)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vocoder")
    ap.add_argument("stage1", nargs="+")
    ap.add_argument("--year", default="2011")
    ap.add_argument("--out", default="samples/resonance")
    ap.add_argument("--torch", action="store_true", help="render with PyTorch even if the C++ chain could")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    G = None
    with tempfile.TemporaryDirectory() as d:
        export_voc(torch.load(args.vocoder, map_location="cpu", weights_only=False), f"{d}/voc.bin")
        for s1 in args.stage1:
            name = os.path.basename(os.path.dirname(s1)) + "_" + os.path.splitext(os.path.basename(s1))[0]
            ck = torch.load(s1, map_location="cpu", weights_only=False)
            out = os.path.join(args.out, name)
            os.makedirs(out, exist_ok=True)
            if args.torch or ck["config"].get("arch") == "keynet2":
                from stage1 import build_stage1, load_vocoder
                if G is None:
                    G = load_vocoder(args.vocoder, args.device)
                net = build_stage1(ck["config"], checkpoint=False).to(args.device).eval()
                net.load_state_dict(ck["ema"])
                ys = {k: render_torch(net, G, p, os.path.join(out, k + ".wav"), args.device, args.year)
                      for k, p in scenarios().items()}
            else:
                export_stage1(ck, f"{d}/s1.bin", year=args.year)
                ys = {k: render(f"{d}/s1.bin", f"{d}/voc.bin", p, os.path.join(out, k + ".wav"), root)
                      for k, p in scenarios().items()}
            report(name, ys)


if __name__ == "__main__":
    main()
