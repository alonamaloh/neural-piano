"""Smooth per-key tuning tables from data/tuning/notes.npz (analysis/fit_tuning.py).

B: one curve for all years (a property of the strings; the per-year values
agree within the fit's resolution): weighted smoothing spline of the per-key
median log B; above the last measured keys, extended along the slope of the
last octave. Cents: a pooled curve built the same way, plus a smooth per-year
correction (quadratic in key over the keys that year covers, held constant
beyond). Writes data/tuning/tuning_smooth.npz and data/tuning/tuning.png.
"""
import numpy as np
from scipy.interpolate import UnivariateSpline
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = np.load("data/tuning/notes.npz")["notes"]
keys = np.arange(88)


def pooled(col, log=False, s_mult=2.0):
    ks, v, w = [], [], []
    for k in keys:
        x = R[R[:, 1] == k, col]
        if len(x) < 8: continue
        x = np.log(np.maximum(x, 1e-7)) if log else x
        med = np.median(x); mad = np.median(np.abs(x - med)) + (0.02 if log else 0.3)
        ks.append(k); v.append(med); w.append(np.sqrt(len(x)) / mad)
    ks, v, w = map(np.array, (ks, v, w))
    sp = UnivariateSpline(ks, v, w=w, s=len(ks) * s_mult)
    out = sp(keys)
    lo, hi = ks.min(), ks.max()
    top = max(lo, hi - 12)                     # extend along the last octave's slope
    out[keys > hi] = sp(hi) + (keys[keys > hi] - hi) * (sp(hi) - sp(top)) / (hi - top)
    out[keys < lo] = sp(lo)
    return out, ks, v


logB, kB, vB = pooled(3, log=True)
cents, kc, vc = pooled(2)
years = np.array(sorted(set(R[:, 0].astype(int))))
cents_year = np.zeros((len(years), 88))
for i, y in enumerate(years):
    ks, d, w = [], [], []
    for k in keys:
        x = R[(R[:, 0] == y) & (R[:, 1] == k), 2]
        if len(x) >= 3:
            ks.append(k); d.append(np.median(x) - cents[k]); w.append(np.sqrt(len(x)))
    ks, d, w = map(np.array, (ks, d, w))
    p = np.polyfit(ks, d, 2, w=w)
    kk = np.clip(keys, ks.min(), ks.max())
    cents_year[i] = cents + np.polyval(p, kk)
np.savez("data/tuning/tuning_smooth.npz", years=years, cents=cents, cents_year=cents_year, B=np.exp(logB),
         measured_max_key=max(kB.max(), kc.max()))
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
ax[0].plot(kc, vc, "o", ms=3, color="0.6", label="median of measured notes")
for i, y in enumerate(years): ax[0].plot(keys, cents_year[i], lw=0.8, alpha=0.7)
ax[0].plot(keys, cents, "k", lw=2, label="pooled curve (thin: per year)")
ax[0].axvspan(kc.max(), 87, color="0.9"); ax[0].set_xlabel("key (0 = A0, 87 = C8)"); ax[0].set_ylabel("cents from equal temperament")
ax[0].set_title("Tuning (grey band: extrapolated)", loc="left"); ax[0].legend(fontsize=8)
ax[1].semilogy(kB, np.exp(vB), "o", ms=3, color="0.6", label="median of measured notes")
ax[1].semilogy(keys, np.exp(logB), "k", lw=2, label="smooth curve")
import torch
kb = torch.exp(torch.load("runs/s1_key2_01/ckpt_60000.pt", map_location="cpu", weights_only=False)["ema"]["log_B"]).numpy().reshape(-1)[:88]
ax[1].semilogy(keys, kb, "--", color="tab:orange", label="KeyNet2's learned B")
ax[1].axvspan(kB.max(), 87, color="0.9"); ax[1].set_xlabel("key"); ax[1].set_ylabel("B")
ax[1].set_title("String stretch (inharmonicity) B", loc="left"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig("data/tuning/tuning.png", dpi=80)
print("measured up to key", kc.max(), "| cents at A0, C4, C8:", f"{cents[0]:+.1f} {cents[39]:+.1f} {cents[87]:+.1f}",
      "| B at A0, C2, C4, C8:", " ".join(f"{np.exp(logB[k]):.1e}" for k in (0, 15, 39, 87)))
