"""Partial-balance calibration of the tone model (fix 1 of the listening feedback, design/research_plan.md).

    python3 analysis/calibrate_partials.py STAGE1_CKPT MODEL_DIR OUT_CKPT [engine flags...]
        MODEL_DIR: ko.bin + res.bin exported from STAGE1_CKPT (renders)

On the isolated notes of analysis/note_compare.py: per note and partial h = 1..16, the level of the
partial in the rendered note minus the real one (dB; FFT of 0.1-0.6 s after the onset, peak within
+-1/4 semitone; only partials at least 15 dB above the real spectrum's local median). Fit on the even-numbered
notes: per partial, a smooth curve over the keyboard (median per 6-key bin, then a 3-bin running mean,
shrunk by n/(n+8) toward 0, clipped to +-6 dB); partials above 16 get partial 16's correction, fading to 0
by partial 24. The correction (render too loud -> negative) is subtracted from the model's per-partial gain
(pan_p, log power, all years). Reports the before / predicted-after differences on the odd-numbered notes.
"""
import math, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/analysis")
import note_compare as nc
import subprocess, soundfile as sf
from export_chain import write_events, EVT_ON, EVT_OFF

H = 16


def levels(x, k, year):
    fp = nc.partials(k, year, H)
    f, S = nc.spectrum(x, 0.1, 0.6)
    out, ok = [], []
    for fh in fp:
        m = (f > fh * 2 ** (-1 / 48)) & (f < fh * 2 ** (1 / 48))
        w = (f > fh * 2 ** (-6 / 48)) & (f < fh * 2 ** (6 / 48))
        pk = S[m].max() if m.any() else 1e-30
        out.append(10 * math.log10(pk + 1e-30)); ok.append(m.any() and pk > 10 ** 1.5 * np.median(S[w]) and fh < 18000)
    return np.array(out), np.array(ok)


def collect(d, flags):
    os.makedirs(nc.TMP, exist_ok=True)
    rows = []
    for pid, k, a, b, v, year in nc.notes():
        x = np.load(f"{nc.ROOT}/data/maestro48s/audio/{pid}.npy", mmap_mode="r")
        real = np.asarray(x[int(a * nc.SR):int((a + 0.7) * nc.SR)], dtype=np.float64).mean(1) / 32768
        write_events([(0.5, EVT_ON, k, float(v)), (0.5 + (b - a), EVT_OFF, k, 0.0)], f"{nc.TMP}/e.bin")
        subprocess.run([f"{nc.ROOT}/cpp/test_core", f"{d}/ko.bin", f"{d}/res.bin", f"{nc.TMP}/e.bin", f"{nc.TMP}/r.wav", "48000",
                        "--seconds", "1.3", "--year", str(nc.YEARS.index(year)), *flags], check=True, capture_output=True)
        g = sf.read(f"{nc.TMP}/r.wav")[0].mean(1)[int(0.5 * nc.SR):int(1.2 * nc.SR)]
        lr, okr = levels(real, k, year)
        lg, _ = levels(g, k, year)
        rows.append((k, v, lg - lr, okr))
    return rows


def fit(rows):
    corr = np.zeros((88, H))
    for h in range(H):
        bins = np.arange(0, 88, 6)
        med, cnt = np.zeros(len(bins)), np.zeros(len(bins))
        for i, b0 in enumerate(bins):
            vals = [r[2][h] for r in rows if b0 <= r[0] < b0 + 6 and r[3][h]]
            if vals:
                med[i], cnt[i] = np.median(vals), len(vals)
        sm = np.array([np.sum((med * cnt)[max(0, i - 1):i + 2]) / max(np.sum(cnt[max(0, i - 1):i + 2]), 1e-9) for i in range(len(bins))])
        n3 = np.array([np.sum(cnt[max(0, i - 1):i + 2]) for i in range(len(bins))])
        sm = np.clip(sm * n3 / (n3 + 8), -6, 6)
        corr[:, h] = np.interp(np.arange(88), bins + 2.5, sm)
    return corr


def report(tag, rows, corr=None):
    groups = (("low bass C1-B1", 3, 15), ("bass C2-B2", 15, 27), ("middle C3-B4", 27, 51), ("treble C5-B5", 51, 64))
    print(f"{tag}: render - real per partial (dB), median")
    print(f"  {'':16s}" + "".join(f"{f'h{h}':>6s}" for h in (1, 2, 3, 4, 6, 8, 12, 16)))
    for lab, lo, hi in groups:
        sel = [r for r in rows if lo <= r[0] < hi]
        if len(sel) < 5: continue
        vals = []
        for h in (1, 2, 3, 4, 6, 8, 12, 16):
            v = [r[2][h - 1] - (corr[r[0], h - 1] if corr is not None else 0) for r in sel if r[3][h - 1]]
            vals.append(np.median(v) if len(v) >= 3 else np.nan)
        print(f"  {lab:16s}" + "".join(f"{x:+6.1f}" for x in vals) + f"   n={len(sel)}")


def main():
    ck_in, d, ck_out, *flags = sys.argv[1:]
    rows = collect(d, flags)
    fit_rows, chk_rows = rows[0::2], rows[1::2]
    print(f"{len(rows)} notes: fit on {len(fit_rows)}, check on {len(chk_rows)}")
    corr = fit(fit_rows)
    report("check notes, before", chk_rows)
    report("check notes, after (predicted)", chk_rows, corr)
    full = np.zeros((88, 32))
    full[:, :H] = corr
    for h in range(H, 32):
        full[:, h] = corr[:, H - 1] * max(0.0, 1 - (h + 1 - H) / 8)
    ck = torch.load(ck_in, map_location="cpu", weights_only=False)
    delta = torch.tensor(-full * math.log(10) / 10, dtype=torch.float32)            # dB -> log power, subtract
    for key in ("ema", "model"):
        if key in ck and "pan_p" in ck[key]:
            ck[key]["pan_p"] = ck[key]["pan_p"] + delta[..., None]
    ck["partial_calibration_db"] = full.tolist()
    torch.save(ck, ck_out)
    np.save(ck_out.replace(".pt", "_rows.npy"), np.array([(r[0], r[1], *r[2], *r[3]) for r in rows]))
    print("wrote", ck_out)


if __name__ == "__main__":
    main()
