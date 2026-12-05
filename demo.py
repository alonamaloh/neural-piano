"""Render demo pieces from MIDI with the C++ chain, next to the real recordings.

    python3 demo.py --stage1 runs/s1_01/ckpt.pt --vocoder runs/gan06/ckpt.pt --out samples/demo

For each chosen validation recording, writes <out>/<name>_chain.wav (MIDI ->
stage 1 -> vocoder, C++ engine, fp16 weights) and <out>/<name>_real.wav (the
same stretch of the real recording), both starting at the beginning of the
piece, and prints the C++ speed and a filter-bank comparison.
"""

import argparse
import os
import subprocess

import numpy as np
import soundfile as sf
import torch

from compare import corr
from data import Corpus, read_index
from export_chain import export_stage1, export_voc, perf_events, write_events
from logbank import LogBank
from midi_features import load_performance
from precompute_spec import file_frames

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--vocoder", required=True)
    ap.add_argument("--out", default="samples/demo")
    ap.add_argument("--data", default="data/maestro16k")
    ap.add_argument("--files", type=int, nargs="+", default=[0, 20, 60, 100])
    ap.add_argument("--seconds", type=float, default=45)
    ap.add_argument("--min-floor", action="store_true", help="turn stage 1's noise floor down as far as is safe")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    models = os.path.join(args.out, "models")
    os.makedirs(models, exist_ok=True)
    s1 = torch.load(args.stage1, map_location="cpu", weights_only=False)
    from stage1 import YEAR_OF
    export_voc(torch.load(args.vocoder, map_location="cpu", weights_only=False), os.path.join(models, "voc.bin"))
    rows = read_index(args.data, "validation")
    corpus = Corpus(args.data, "validation", preload=False)
    bank = LogBank().cuda()
    for f in args.files:
        r = rows[f]
        name = f"{f:03d}_{r.get('composer', 'piece')[:20].replace(' ', '_')}_{YEAR_OF[r['id']]}"
        perf = load_performance(os.path.join(args.data, "midi", r["id"] + ".midi"))
        year = YEAR_OF[r["id"]]          # imitate the recording's own year
        spec_bin = os.path.join(models, f"spec_{year}.bin")
        if not os.path.exists(spec_bin):
            export_stage1(s1, spec_bin, year=year if "years" in s1["config"] else None,
                          min_floor=args.min_floor)
        ev = [e for e in perf_events(perf) if e[0] < args.seconds]
        evp = os.path.join(models, f"events_{f}.bin")
        write_events(ev, evp)
        out = os.path.join(args.out, name + "_chain.wav")
        speed = subprocess.run([os.path.join(ROOT, "cpp", "chain16"), spec_bin,
                                os.path.join(models, "voc.bin"), evp, out, "--seconds", str(args.seconds)],
                               capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
        real = corpus.audio(f)[:int(args.seconds * 16000)]
        sf.write(os.path.join(args.out, name + "_real.wav"), real.astype(np.float32) / 32768, 16000)
        gen = (sf.read(out)[0] * 32768).astype(np.int16)
        n = min(len(gen), len(real))
        R, G = file_frames(bank, real[:n], seconds=3)[200:], file_frames(bank, gen[:n], seconds=3)[200:]
        db = lambda x: 20 * np.log10(np.sqrt((x[:n].astype(np.float64) ** 2).mean()) / 32768)
        print(f"{name}: {speed}; filter-bank corr {corr(G, R):+.3f}, dB err {np.abs(G - R).mean() * 13.03:.2f}, "
              f"loudness chain {db(gen):.1f} vs real {db(real):.1f} dB", flush=True)


if __name__ == "__main__":
    main()
