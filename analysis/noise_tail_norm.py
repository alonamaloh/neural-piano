"""Calibration for the hall tail of the noise (thud, action noise): how much filter-bank power each room band produces.

    python3 analysis/noise_tail_norm.py        # writes data/tuning/noise_tail_norm.npz

The noise tail is rendered with the room branch's 24 band-noise filters (resid2.band_filters, independent unit-variance
white noise per band). For each band: its filter-bank frames (LogBank BANK48, the model's units) averaged over a few
seconds give M[band, bin], the bank power per bin for unit amplitude. Each bank bin is assigned to the band containing
its centre frequency; c_band = 1 / (power that band's own bins receive), so a band amplitude A gives its bins a total bank
power of A^2 / c_band. The engine then sets A^2 = c_band * sum over the band's bins of the wanted tail power (bank units).
"""
import os, sys
import numpy as np
import torch
from scipy.signal import sosfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from resid2 import band_filters, band_edges, N_BANDS
from logbank import LogBank, BANK48

SR, SEC = 48000, 3.0


def main():
    torch.set_num_threads(16)
    bank = LogBank(**BANK48)
    nb = BANK48["n_bins"]
    fb = 27.5 * 2 ** (np.arange(nb) / 24)
    e = band_edges()
    band_of_bin = np.clip(np.searchsorted(e, fb, side="right") - 1, 0, N_BANDS - 1)
    rng = np.random.default_rng(0)
    M = np.zeros((N_BANDS, nb))
    pre = int(1.0 * SR)
    for b, sos in enumerate(band_filters()):
        x = sosfilt(sos, rng.standard_normal(pre + int(SEC * SR)))
        with torch.no_grad():
            f = bank.frames(torch.tensor(x, dtype=torch.float32)[None])[0, pre // BANK48["hop"]:]   # log power
        M[b] = np.exp(f.numpy()).mean(0)
        print(f"band {b:2d} ({e[b]:7.0f}-{e[b+1]:7.0f} Hz): own bins receive {M[b, band_of_bin == b].sum() / M[b].sum():.0%} of its bank power", flush=True)
    own = np.array([M[b, band_of_bin == b].sum() for b in range(N_BANDS)])
    c_band = 1.0 / np.maximum(own, 1e-30)
    np.savez(f"{ROOT}/data/tuning/noise_tail_norm.npz", M=M, band_of_bin=band_of_bin, c_band=c_band, edges=e)
    print("bins per band:", np.bincount(band_of_bin, minlength=N_BANDS).tolist())


if __name__ == "__main__":
    main()
