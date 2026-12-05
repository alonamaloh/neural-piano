"""Score free-running generation of every new checkpoint of a run.

    python3 eval_free.py runs/vocoder04_gentle [--once]

Watches <run>/ckpt.pt. For each new step: exports the averaged weights for the
C++ engine, generates 3 s on a fixed set of validation clips (primed with 1 s
of real audio, 2 seeds, temperatures 1.0 and 0.7), and compares each with
the real recording. Appends one row per temperature to <run>/free_eval.csv:

  corr      filter-bank correlation with the real clip (1 = perfect), mean
  db_err    mean |dB difference| between filter-bank spectrograms
  burst     loudest 0.5 s of generated / loudest 0.5 s of real (RMS); 1 = right
  hiss      3-8 kHz power of generated vs real, dB; 0 = right
"""

import argparse
import csv
import os
import subprocess
import time

import numpy as np
import soundfile as sf
import torch
from scipy.signal import welch

from compare import bank_logpow, corr
from logbank import HOP, LogBank

CLIPS = [0, 20, 60, 100]      # validation rows; 3 s starting at 30 s
SEEDS = [0, 1]
TEMPS = [1.0, 0.7]
START, SECONDS, PRIME = 30, 3, 1
ROOT = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(ROOT, "cpp", "piano")


def sh(cmd):
    subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def prepare(work, ckpt, data):
    """Jobs and real audio for the fixed clips (made once)."""
    from data import Corpus
    os.makedirs(work, exist_ok=True)
    audio = None
    for f in CLIPS:
        job = os.path.join(work, f"job_f{f}.bin")
        if not os.path.exists(job):
            sh(["python3", "export_cpp.py", ckpt, "--out", os.path.join(work, "tmp_model.bin"),
                "--data", data, "--file", str(f), "--start", str(START), "--seconds", str(SECONDS),
                "--prime", str(PRIME), "--job", job])
        real = os.path.join(work, f"real_f{f}.wav")
        if not os.path.exists(real):
            audio = audio or Corpus(data, "validation", preload=False)
            a = audio.audio(f)
            sf.write(real, a[START * 16000:(START + SECONDS) * 16000] / 32768, 16000)
            pre = a[(START - 1) * 16000:START * 16000].astype(np.float32) / 32768
            np.save(os.path.join(work, f"pre_f{f}.npy"), pre)


def rms_windows(x, n=8000):
    return np.array([np.sqrt((x[i:i + n] ** 2).mean()) for i in range(0, len(x) - n + 1, n)])


def evaluate(run, work, step, bank):
    model = os.path.join(work, "model.bin")
    sh(["python3", "export_cpp.py", os.path.join(run, "ckpt.pt"), "--out", model])
    procs, outs = [], []
    for f in CLIPS:
        for s in SEEDS:
            for t in TEMPS:
                out = os.path.join(work, f"gen_f{f}_s{s}_t{t}.wav")
                procs.append(subprocess.Popen([ENGINE, model, os.path.join(work, f"job_f{f}.bin"), out,
                                               "--temperature", str(t), "--seed", str(s)],
                                              stdout=subprocess.DEVNULL))
                outs.append((f, s, t, out))
    for p in procs:
        p.wait()
    rows = []
    for t in TEMPS:
        m = {"corr": [], "db_err": [], "burst": [], "hiss": []}
        for f, s, t2, out in outs:
            if t2 != t:
                continue
            real = sf.read(os.path.join(work, f"real_f{f}.wav"))[0].astype(np.float32)
            gen = sf.read(out)[0].astype(np.float32)
            pre = np.load(os.path.join(work, f"pre_f{f}.npy"))
            # filter bank warmed up on the real second before the clip (as when generating)
            k0 = len(pre) // HOP
            R = bank_logpow(bank, np.concatenate([pre, real]), "cuda")[k0:]
            G = bank_logpow(bank, np.concatenate([pre, gen]), "cuda")[k0:]
            n = min(len(R), len(G))
            m["corr"].append(corr(G[:n], R[:n]))
            m["db_err"].append(np.abs(G[:n] - R[:n]).mean() * 10 / np.log(10))
            m["burst"].append(rms_windows(gen).max() / max(rms_windows(real).max(), 1e-6))
            fr, pr = welch(real, 16000, nperseg=2048)
            _, pg = welch(gen, 16000, nperseg=2048)
            band = (fr >= 3000) & (fr < 8000)
            m["hiss"].append(10 * np.log10(pg[band].sum() / max(pr[band].sum(), 1e-20)))
        rows.append(dict(step=step, temperature=t, **{k: float(np.mean(v)) for k, v in m.items()},
                         burst_max=float(np.max(m["burst"]))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--data", default="data/maestro16k")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--poll", type=float, default=60)
    args = ap.parse_args()

    work = os.path.join(args.run, "free_eval")
    ckpt = os.path.join(args.run, "ckpt.pt")
    log_path = os.path.join(args.run, "free_eval.csv")
    done = set()
    if os.path.exists(log_path):
        with open(log_path) as f:
            done = {int(r["step"]) for r in csv.DictReader(f)}
    bank = LogBank(16000).cuda()
    prepared = False
    while True:
        if os.path.exists(ckpt):
            step = torch.load(ckpt, map_location="cpu", weights_only=False)["step"]
            if step not in done:
                if not prepared:
                    prepare(work, ckpt, args.data)
                    prepared = True
                t0 = time.time()
                rows = evaluate(args.run, work, step, bank)
                new = not os.path.exists(log_path)
                with open(log_path, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    if new:
                        w.writeheader()
                    w.writerows(rows)
                for r in rows:
                    print(f"step {step:7d}  T={r['temperature']:.1f}  corr {r['corr']:+.3f}  "
                          f"dB err {r['db_err']:5.1f}  burst {r['burst']:5.2f} (max {r['burst_max']:5.2f})  "
                          f"hiss {r['hiss']:+5.1f} dB   [{time.time() - t0:.0f}s]", flush=True)
                done.add(step)
        if args.once:
            break
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
