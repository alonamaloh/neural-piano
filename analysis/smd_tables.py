"""SMD's own tables, measured like MAESTRO's: tuning per key, L/R phase per partial, room decay.

Runs analysis/fit_tuning.py, fit_stereo.py and fit_reverb.py on data/smd48 (training pieces) and writes
data/tuning/smd_tables.npz: cents [88] (smooth: MAESTRO's pooled curve + a quadratic SMD offset),
B [88] (MAESTRO's smooth curve scaled by SMD's median ratio), phase [88, 32] (circular mean, filled
from neighbours), coherence, and the reverb fits. Prints a comparison with MAESTRO.
"""
import os
import csv, sys
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/analysis")
import fit_tuning as ft
import fit_reverb as fr

SMD = f"{ROOT}/data/smd48"
CODE = 3000                     # stands for "SMD" where a year number is expected


def main():
    ids = [r["id"] for r in csv.DictReader(open(f"{SMD}/index.csv")) if r["split"] == "train"]
    ft.D48 = SMD; fr.D48 = SMD
    with Pool(12) as p:
        notes = [x for r in p.map(ft.one, [(i, str(CODE)) for i in ids]) for x in r]
    R = np.array(notes)
    T = np.load(f"{ROOT}/data/tuning/tuning_smooth.npz")
    keys = np.arange(88)
    ks, d, w, ratio = [], [], [], []
    for k in keys:
        x = R[R[:, 1] == k]
        if len(x) >= 3:
            ks.append(k); d.append(np.median(x[:, 2]) - T["cents"][k]); w.append(np.sqrt(len(x)))
            ratio.append(np.median(np.log(np.maximum(x[:, 3], 1e-7) / T["B"][k])))
    ks, d, w, ratio = map(np.array, (ks, d, w, ratio))
    p2 = np.polyfit(ks, d, 2, w=w)
    cents = T["cents"] + np.polyval(p2, np.clip(keys, ks.min(), ks.max()))
    b_scale = float(np.exp(np.median(ratio)))
    B = T["B"] * b_scale
    print(f"tuning: {len(R)} isolated notes, {len(ks)} keys measured; SMD vs MAESTRO pooled: median {np.median(d):+.1f} cents "
          f"(quadratic offset at A0/C4/C8: {np.polyval(p2, 0):+.1f}/{np.polyval(p2, 39):+.1f}/{np.polyval(p2, 87):+.1f}); "
          f"stretch B x{b_scale:.2f}")

    import fit_stereo as fs
    fs.D48 = SMD
    fs.T = dict(years=np.array([CODE]), cents_year=cents[None], B=B)
    fs.YEARS = [CODE]
    with Pool(12) as p:
        st = np.array([x for r in p.map(fs.one, [(i, str(CODE)) for i in ids]) for x in r])
    P = 32
    ph = np.zeros((88, P)); coh = np.zeros((88, P)); have = np.zeros((88, P), bool)
    for k in range(88):
        for h in range(1, P + 1):
            m = (st[:, 2] == k) & (st[:, 3] == h)
            if m.sum() >= 3:
                z = np.mean(np.exp(1j * st[m, 5])); ph[k, h - 1], coh[k, h - 1], have[k, h - 1] = np.angle(z), abs(z), True
    for k in range(88):                                   # fill gaps from the nearest key with data
        for h in range(P):
            if not have[k, h]:
                c = np.where(have[:, h])[0]
                if len(c):
                    kk = c[np.argmin(np.abs(c - k))]; ph[k, h], coh[k, h] = ph[kk, h], coh[kk, h]
    print(f"stereo: {len(st)} partial measurements; {have.mean():.0%} of (key, partial) measured directly; "
          f"median consistency {np.median(coh[have]):.2f}; R-L level {np.median(st[:, 6]):+.1f} dB")

    with Pool(12) as p:
        rv = [x for r in p.map(fr.one, [(i, str(CODE)) for i in ids]) for x in r]
    rv = np.array(rv)
    if len(rv):
        med = [np.nanmedian(rv[:, 3 + j]) for j in range(len(fr.BANDS))]
        print(f"room: {len(rv)} release moments; RT60 by band " + "  ".join(f"{lo}-{hi}: {m:.2f} s" for (lo, hi), m in zip(fr.BANDS, med)))
    np.savez(f"{ROOT}/data/tuning/smd_tables.npz", cents=cents, B=B, phase=ph, coherence=coh, notes=R, stereo=st, reverb=rv)


if __name__ == "__main__":
    main()
