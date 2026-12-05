"""Streaming spectrogram inversion by gradient descent (the "no vocoder" idea).

Target: LogBank48 frames (228 bins, 2 ms) of a real 48 kHz clip (mono).
For each 96-sample block, in order: start from a guess, run Adam on the
block's samples so the bank's frame(s) match the target, commit the block,
carry the bank's filter states forward. The past is the real second before
the clip (like the vocoder's warm-up).

Variants (env VARIANT):
  zero   start each block from zeros, fit 1 frame
  lpc    start from a linear-prediction continuation of the own past output
         (keeps ringing partials going), fit 1 frame
  lpcLA  as lpc, but optimize the next LA blocks together against their LA
         frames and commit only the first (LA * 2 ms of extra latency)
Reports log-power error (dB) per frequency range, line sharpness, and writes
samples/invert_test/<variant>.wav. CPU only.
"""
import os, sys, time
import numpy as np
import soundfile as sf
import torch
from scipy.linalg import solve_toeplitz

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/analysis")
from data48 import Corpus48
from logbank import BANK48, ORDER, LOG_FLOOR, LogBank, bin_frequencies
from model import linear_scan_torch

torch.set_num_threads(int(os.environ.get("THREADS", 6)))
SR, H = 48000, BANK48["hop"]
CLIP, START, SEC = int(os.environ.get("CLIP", 20)), 30.0, float(os.environ.get("SEC", 1.5))
VARIANT = os.environ.get("VARIANT", "lpc")
LA = int(os.environ.get("LA", 4)) if VARIANT == "lpcLA" else 1
STEPS, LR = int(os.environ.get("STEPS", 20)), float(os.environ.get("LR", 0.05))   # LR relative to recent RMS
OUT = f"{ROOT}/samples/invert_test"

bank = LogBank(**BANK48)
a = bank.a                                  # complex [N]
log_a = torch.log(a)
gain = bank.gain                            # real [N]
N = a.shape[0]


def run_bank(x, states):
    """x [T] real; states: list of ORDER complex [N]. Returns log power frames [T//H, N], new states."""
    T = x.shape[0]
    y = (x[:, None] * gain).to(torch.complex64)[None]          # [1, T, N]
    new = []
    for s in range(ORDER):
        la = log_a.expand(1, T, N)
        y = linear_scan_torch(la, y, states[s][None])
        new.append(y[0, -1])
        if s < ORDER - 1:
            y = y * gain
    p = (y.real ** 2 + y.imag ** 2)[0].view(T // H, H, N).mean(1)
    return torch.log(p + LOG_FLOOR), new


def lpc_continue(past, n, order=256, ctx=4096):
    """Extrapolate n samples from the past with an order-`order` linear predictor."""
    x = past[-ctx:].astype(np.float64)
    r = np.correlate(x, x, "full")[ctx - 1:ctx + order]
    r[0] *= 1.0001
    c = solve_toeplitz(r[:order], r[1:order + 1]) * 0.9995 ** np.arange(1, order + 1)   # slightly damped: cannot grow
    buf = list(x[-order:])
    out = []
    for _ in range(n):
        v = float(np.dot(c, buf[::-1][:order]))
        out.append(v); buf.append(v); buf.pop(0)
    return np.array(out, np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    val = Corpus48(f"{ROOT}/data/maestro48s", "validation")
    pre = int(1.0 * SR)
    n = int(SEC * SR) // H * H
    x = torch.from_numpy(val.clip(CLIP, int(START * SR) - pre, pre + n + LA * H).mean(0))
    with torch.no_grad():
        zero = [torch.zeros(N, dtype=torch.complex64) for _ in range(ORDER)]
        target, _ = run_bank(x, zero)                      # real frames (whole thing, from silence)
        _, states = run_bank(x[:pre], zero)                # bank state after the real past
    target = target[pre // H:]
    past = x[:pre].numpy().copy()
    out = []
    t0 = time.time()
    for k in range(n // H):
        if VARIANT == "zero":
            init = np.zeros(LA * H, np.float32)
        else:
            init = lpc_continue(np.concatenate([past] + out) if out else past, LA * H)
        blk = torch.tensor(init, requires_grad=True)
        hist = np.concatenate([past] + out)[-4096:]
        opt = torch.optim.Adam([blk], lr=LR * max(1e-5, float(np.sqrt((hist ** 2).mean()))))
        tgt = target[k:k + LA]
        for _ in range(STEPS):
            lp, _ = run_bank(blk, states)
            loss = (lp - tgt).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            commit = blk[:H].detach().clamp(-1, 1)
            _, states = run_bank(commit, states)
        out.append(commit.numpy())
        if k % 100 == 0:
            print(f"  block {k}/{n // H}  {time.time() - t0:.0f} s", flush=True)
    y = np.concatenate(out)
    sf.write(f"{OUT}/{VARIANT}_f{CLIP}.wav", y, SR)
    sf.write(f"{OUT}/real_f{CLIP}.wav", x[pre:pre + n].numpy(), SR)
    # errors: frames of the generated signal (bank run from the real past) vs. target
    with torch.no_grad():
        _, st = run_bank(x[:pre], zero)
        gen, _ = run_bank(torch.from_numpy(y), st)
    err = (gen - target[:gen.shape[0]]).abs() * 10 / np.log(10)          # dB
    f = bin_frequencies(N).numpy()
    print(f"\n{VARIANT} (look-ahead {LA} frames, {STEPS} steps): frame error, dB, by range")
    for lo, hi in [(0, 100), (100, 500), (500, 2000), (2000, 8000), (8000, 24000)]:
        m = (f >= lo) & (f < hi)
        print(f"  {lo:5d}-{hi:<5d} Hz  {err[:, m].mean():5.2f}")
    print(f"  all bins       {err.mean():5.2f}")
    from osc_ceiling import sharp, BANDS
    hs, ws = sharp(y.astype(np.float64), SR)
    hr, wr = sharp(x[pre:pre + n].numpy().astype(np.float64), SR)
    print("  line height (gen / real), dB: " + "  ".join(f"{lo / 1000:g}-{hi / 1000:g}k {a:.1f}/{b:.1f}"
                                                   for (lo, hi), a, b in zip(BANDS[1:4], hs[1:4], hr[1:4])))
    print("  line width  (gen / real), Hz: " + "  ".join(f"{lo / 1000:g}-{hi / 1000:g}k {a:.1f}/{b:.1f}"
                                                   for (lo, hi), a, b in zip(BANDS[1:4], ws[1:4], wr[1:4])))


if __name__ == "__main__":
    main()
