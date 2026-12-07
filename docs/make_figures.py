"""Figures for docs/how_it_works.md, made from the real recordings, measurements and models.

    python3 docs/make_figures.py            # writes docs/img/*.png (CPU only, a few minutes)

Needs data/maestro48s (the converted MAESTRO audio, not in the repository), the tone network's
checkpoint (TONE below, the one exported to plugin/models) and the C++ engine built in cpp/test_core.
"""
import csv, math, os, subprocess, sys

import numpy as np
import soundfile as sf
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import stft

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import stage1
stage1.use_data("data/maestro48s")
stage1.add_year("3000")                       # the released models include the SMD studio piano as an 11th recording
from stage1 import YEARS, YEAR_OF, build_stage1, frame_features
from midi_features import Performance, load_performance, clip_events, collate_events, encode_time
from export_chain import perf_events, write_events
from logbank import LogBank, BANK48

OUT = "docs/img"
TONE = "runs/joint_02/s1_6000_hall.pt"       # the tone network in plugin/models (v0.3)
TMP = os.environ.get("CLAUDE_JOB_DIR", "/tmp") + "/tmp/docfig"
SR = 48000
BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#b4b4b4", "#2b2b2b"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.labelcolor": INK, "xtick.color": "#555555",
                     "ytick.color": "#555555", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
                     "figure.dpi": 110, "savefig.bbox": "tight"})
NOTE_NAMES = ["A", "A#", "B", "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#"]
name = lambda k: f"{NOTE_NAMES[k % 12]}{(k + 9) // 12}"          # key index 0 = A0


def save(fig, n):
    fig.savefig(f"{OUT}/{n}.png"); plt.close(fig); print("wrote", n)


def load_net():
    ck = torch.load(TONE, map_location="cpu", weights_only=False)
    net = build_stage1(ck["config"], checkpoint=False).eval()
    net.load_state_dict(ck["ema"], strict=False)
    return net


def perf_of(notes, sustain=(), dur=4.0):
    """notes: (key index, on, off, velocity 0..1); sustain: (time, value) steps."""
    on = [[] for _ in range(88)]; off = [[] for _ in range(88)]; vel = [[] for _ in range(88)]
    for k, a, b, v in sorted(notes, key=lambda n: n[1]):
        on[k].append(a); off[k].append(b); vel[k].append(v)
    peds = [(np.array([0.0] + [t for t, _ in sustain]), np.array([0.0] + [v for _, v in sustain]))] + \
           [(np.array([0.0]), np.array([0.0]))] * 2
    return Performance([np.array(x) for x in on], [np.array(x) for x in off], [np.array(x) for x in vel], peds, dur)


@torch.no_grad()
def run_net(net, perf, dur, year):
    n = int(dur * 500)
    ev = {k: torch.from_numpy(v) for k, v in collate_events([clip_events(perf, 0.0, dur + 0.01)]).items()}
    f = frame_features(ev, n, "cpu")
    pred, _, info = net(f, None, torch.tensor([YEARS.index(year)]), parts=True)
    return pred[0], info


def isolated_note(key_lo=12, key_hi=30, min_hold=1.2):
    """A real isolated, held bass note with the pedal up: (piece id, key, onset, offset, year)."""
    rows = [r for r in csv.DictReader(open("data/maestro48s/index.csv")) if r["split"] == "validation"]
    for r in rows:
        p = load_performance(f"data/maestro48s/midi/{r['id']}.midi")
        allon = np.sort(np.concatenate([o for o in p.onsets if len(o)]))
        st, sv = p.pedals[0]
        for k in range(key_lo, key_hi):
            for a, b, v in zip(p.onsets[k], p.offsets[k], p.velocities[k]):
                if b - a < min_hold or v < 0.4: continue
                near = allon[(allon > a - 1.5) & (allon < a + min_hold + 0.3)]
                if len(near) != 1: continue
                i = np.searchsorted(st, a, side="right") - 1
                if sv[max(i, 0)] > 0.1 or np.any((st > a) & (st < a + min_hold)): continue
                return r["id"], k, a, b, YEAR_OF[r["id"]]
    raise RuntimeError("no isolated note found")


# ---------------------------------------------------------------- figures

def fig_partials(note):
    """A real bass note's spectrum: partials vs exact multiples of the fundamental."""
    pid, k, a, b, year = note
    T = np.load("data/tuning/tuning_smooth.npz")
    yi = [str(int(y)) for y in T["years"]].index(year)
    f0 = 440 * 2 ** ((k - 48) / 12) * 2 ** (T["cents_year"][yi, k] / 1200)
    B = T["B"][k]
    x = np.load(f"data/maestro48s/audio/{pid}.npy", mmap_mode="r")
    seg = np.asarray(x[int((a + 0.05) * SR):int((a + 0.65) * SR)], dtype=np.float64).mean(1) / 32768
    win = np.hanning(len(seg)); n = 1 << 18
    S = np.abs(np.fft.rfft(seg * win, n)); fr = np.fft.rfftfreq(n, 1 / SR)
    db = 20 * np.log10(S / S.max() + 1e-9)
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.2), constrained_layout=True)
    hmax = 30
    m = fr < f0 * hmax * 1.12
    ax[0].plot(fr[m], db[m], color=INK, lw=0.7)
    for h in range(1, hmax + 1):
        ax[0].axvline(h * f0, color=ORANGE, lw=0.8, ls=(0, (3, 3)), alpha=0.8)
    ax[0].set_xlim(0, f0 * hmax * 1.1); ax[0].set_ylim(-90, 3)
    ax[0].set_title(f"A real note: {name(k)} ({f0:.1f} Hz), {year} recording, first 0.6 s")
    ax[0].set_ylabel("level (dB)"); ax[0].set_xlabel("frequency (Hz)")
    ax[0].text(0.99, 0.95, "dashed: exact multiples of the fundamental", transform=ax[0].transAxes, ha="right",
               va="top", color=ORANGE)
    # zoom on partials 18-24: the peaks drift above the multiples, onto the stretched formula
    lo, hi = 17.5, 24.5
    m = (fr > lo * f0) & (fr < hi * f0 * math.sqrt(1 + B * hi ** 2))
    ax[1].plot(fr[m], db[m], color=INK, lw=0.8)
    for h in range(18, 25):
        ax[1].axvline(h * f0, color=ORANGE, lw=1.0, ls=(0, (3, 3)))
        ax[1].axvline(h * f0 * math.sqrt(1 + B * h * h), color=BLUE, lw=1.4)
        ax[1].text(h * f0 * math.sqrt(1 + B * h * h), 1, f"{h}", color=INK, ha="center", va="bottom", fontsize=9)
    ax[1].set_ylim(-90, 8); ax[1].set_xlabel("frequency (Hz)"); ax[1].set_ylabel("level (dB)")
    ax[1].set_title(f"Zoom on partials 18–24: orange dashed = h × f0;  blue = h × f0 × √(1 + B h²), B = {B:.1e}")
    save(fig, "partials")


def fig_tuning():
    T = np.load("data/tuning/tuning_smooth.npz")
    keys = np.arange(88)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for i in range(len(T["years"])):
        ax[0].plot(keys, T["cents_year"][i], color=GRAY, lw=0.8)
    ax[0].plot(keys, T["cents"], color=BLUE, lw=2)
    ax[0].axhline(0, color="#888888", lw=0.8)
    ax[0].set_title("Tuning: the bass is lowered, the treble raised")
    ax[0].set_ylabel("cents from equal temperament (A4 = 440 Hz)")
    ax[0].text(3, T["cents"].max() * 0.85, "blue: all years pooled\ngray: each recording year", color=INK, fontsize=9)
    ax[1].semilogy(keys, T["B"], color=BLUE, lw=2)
    ax[1].set_title("Inharmonicity B: how much the partials stretch")
    ax[1].set_ylabel("B")
    for a in ax:
        a.set_xticks([0, 15, 27, 39, 51, 63, 75, 87]); a.set_xticklabels([name(k) for k in [0, 15, 27, 39, 51, 63, 75, 87]])
        a.set_xlabel("key")
    save(fig, "tuning")


def fig_filterbank(net, note):
    bank = LogBank(**BANK48)
    fig, ax = plt.subplots(figsize=(10, 3.4), constrained_layout=True)
    f = np.geomspace(300, 700, 2000)
    for i, b in enumerate(range(94, 103)):                        # bands around A4 (bin 96 = A4)
        r = net.response(torch.tensor(f, dtype=torch.float32))[:, b].numpy()
        ax.plot(f, 10 * np.log10(r + 1e-12), color=BLUE if b != 96 else ORANGE, lw=1.2 if b != 96 else 2)
    ax.set_xscale("log"); ax.set_ylim(-30, 1); ax.set_xlim(300, 700)
    ax.set_xticks([330, 370, 415, 440, 466, 523, 587, 659]); ax.set_xticklabels(["E4", "F#4", "G#4", "A4", "A#4", "C5", "D5", "E5"])
    ax.minorticks_off()
    ax.set_ylabel("response (dB)"); ax.set_xlabel("frequency")
    ax.set_title("Nine of the 228 filter-bank bands, two per semitone (orange: the A4 band)")
    save(fig, "filterbank")


def fig_frames(net):
    """Real filter-bank frames vs the tone network's prediction, a few seconds of a real piece."""
    rows = [r for r in csv.DictReader(open("data/maestro48s/index.csv")) if r["split"] == "validation"]
    r = rows[3]; pid = r["id"]; year = YEAR_OF[pid]
    t0, dur = 20.0, 5.0
    perf = load_performance(f"data/maestro48s/midi/{pid}.midi")
    spec = np.load(f"data/maestro48s/spec/{pid}.npy", mmap_mode="r")
    from stage1 import dequantize
    k0 = int(t0 * 500)
    real = dequantize(np.asarray(spec[k0:k0 + int(dur * 500)]))                 # [T, 2, nb] normalized log
    n = int(dur * 500); burn = 1000
    ev = {k: torch.from_numpy(v) for k, v in collate_events([clip_events(perf, t0 - burn / 500, t0 + dur + 0.01)]).items()}
    with torch.no_grad():
        pred, _ = net(frame_features(ev, n + burn, "cpu"), None, torch.tensor([YEARS.index(year)]))
    pred = pred[0, burn:].numpy()
    to_db = lambda x: (3 * x - 16) * 10 / math.log(10)                          # x = (log power + 16) / 3 -> dB
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True, constrained_layout=True)
    for a, x, t in zip(ax, (real, pred), (f"Real recording: {r['composer']}, {r['title']} ({year}), from 0:20",
                                          "Tone network's prediction from the MIDI alone (before any audio is made)")):
        im = a.imshow(to_db(x.mean(1)).T, origin="lower", aspect="auto", cmap="magma", vmin=-110, vmax=-20,
                      extent=(0, dur, 0, x.shape[-1]))
        a.set_title(t); a.set_ylabel("band")
        a.set_yticks([0, 24, 48, 72, 96, 120, 144, 168, 192, 216])
        a.set_yticklabels(["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9"])
        a.grid(False)
    ax[1].set_xlabel("seconds")
    fig.colorbar(im, ax=ax, label="dB", shrink=0.7)
    save(fig, "frames")


def fig_time_code():
    t = np.geomspace(1e-4, 60, 400)
    fig, ax = plt.subplots(figsize=(6.5, 3), constrained_layout=True)
    ax.semilogx(t, encode_time(t), color=BLUE, lw=2)
    for v, lab in ((0.002, "2 ms"), (0.05, "50 ms"), (1, "1 s"), (30, "30 s")):
        ax.plot([v], [encode_time(v)], "o", color=BLUE, ms=6, mec="white", mew=2)
        ax.annotate(lab, (v, encode_time(v)), textcoords="offset points", xytext=(6, -12), color=INK, fontsize=9)
    ax.set_xlabel("time since the key went down (s)"); ax.set_ylabel("value given to the network")
    ax.set_title("The time code: fine detail right after an event")
    save(fig, "time_code")


def fig_envelopes(net):
    """Partial envelopes of a struck, held and released note, from the tone network."""
    k = 39                                                       # C4
    perf = perf_of([(k, 0.2, 1.7, 0.6)], dur=3.0)
    _, info = run_net(net, perf, 3.0, "2011")
    q = info["q"][0, :, :, k, :].mean(1).numpy()                 # [T, P], both channels averaged
    t = np.arange(q.shape[0]) / 500
    db = 10 * np.log10(q * math.exp(-16) + 1e-14)
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    cols = [BLUE, ORANGE, AQUA]
    for i, h in enumerate((1, 2, 3)):
        ax.plot(t, db[:, h - 1], color=cols[i], lw=2, label=f"partial {h}")
    for h in (6, 10, 16):
        ax.plot(t, db[:, h - 1], color=GRAY, lw=1)
        j = int(1.0 * 500); ax.text(1.02, db[j, h - 1], f"{h}", color="#777777", fontsize=8, va="center")
    ax.axvspan(0.2, 1.7, color="#f2f2f2", zorder=0)
    ax.text(0.22, -20, "key held", color="#777777", fontsize=9)
    ax.axvline(1.7, color="#888888", lw=0.8)
    ax.text(1.72, -20, "key released: the damper stops the string\n(dry sound; the hall's echo is a separate part)", color="#777777", fontsize=9, va="top")
    ax.set_ylim(-110, -15); ax.set_xlim(0, 2.6)
    ax.set_xlabel("seconds"); ax.set_ylabel("partial level (dB)")
    ax.set_title("C4, velocity 76: each partial gets its own envelope from the tone network (gray: partials 6, 10, 16)")
    ax.legend(loc="lower left")
    save(fig, "envelopes")


def fig_sympathetic(net):
    """Energy in the strings that were NOT played, with the sustain pedal up vs down."""
    chord = [27, 31, 34, 39]                                        # C3 E3 G3 C4
    notes = [(k, 0.2, 0.5, 0.7) for k in chord]
    others = [k for k in range(88) if k not in chord]
    fig, ax = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
    for lab, sus, c in (("sustain pedal up", (), GRAY), ("sustain pedal down", ((0.05, 1.0),), BLUE)):
        _, info = run_net(net, perf_of(notes, sus, dur=3.0), 3.0, "2011")
        q = info["q"][0].mean(1)[:, others].sum((1, 2)).numpy()
        t = np.arange(len(q)) / 500
        ax.plot(t, 10 * np.log10(q * math.exp(-16) + 1e-14), color=c, lw=2, label=lab)
    ax.axvspan(0.2, 0.5, color="#f2f2f2", zorder=0); ax.text(0.22, -135, "C major chord held", color="#777777", fontsize=9)
    ax.set_xlabel("seconds"); ax.set_ylabel("total level of the other 84 strings (dB)")
    ax.set_title("Sympathetic ringing: strings nobody played pick up the chord when the dampers are lifted")
    ax.legend(loc="center right")
    save(fig, "sympathetic")


def fig_stereo():
    z = np.load("data/tuning/stereo_phase.npz")
    yi = [int(y) for y in z["years"]].index(2011)
    ph, coh = z["phase"][yi], z["coherence"][yi]
    fig, ax = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
    src = z["source"][yi]
    rgba = plt.get_cmap("twilight")((ph.T + np.pi) / (2 * np.pi))
    rgba[(src != 1).T] = (0.93, 0.93, 0.93, 1.0)                 # not measured directly in this year: light gray
    ax.imshow(rgba, origin="lower", aspect="auto", extent=(-0.5, 87.5, 0.5, 32.5))
    ax.set_xticks([0, 15, 27, 39, 51, 63, 75, 87]); ax.set_xticklabels([name(k) for k in [0, 15, 27, 39, 51, 63, 75, 87]])
    ax.set_xlabel("key"); ax.set_ylabel("partial number"); ax.grid(False)
    ax.set_title("Measured left/right phase difference of each partial, 2011 recordings (gray: too few clean notes)")
    sm = plt.cm.ScalarMappable(cmap="twilight", norm=plt.Normalize(-180, 180))
    fig.colorbar(sm, ax=ax, label="phase difference (degrees)", shrink=0.8)
    save(fig, "stereo_phase")


def fig_reverb():
    z = np.load("data/tuning/reverb_events.npz")
    R, bands = z["R"], z["bands"]
    centers = np.sqrt(bands[:, 0] * bands[:, 1])
    fig, ax = plt.subplots(figsize=(7.5, 3.6), constrained_layout=True)
    years = sorted(set(int(y) for y in R[:, 0]))
    allmed = []
    for y in years:
        m = R[:, 0] == y
        if m.sum() < 6: continue
        med = [np.nanmedian(R[m, 3 + j]) for j in range(len(bands))]
        ax.plot(centers, med, color=GRAY, lw=0.8, marker="o", ms=3)
        allmed.append(med)
    ax.plot(centers, np.nanmedian(np.array(allmed), 0), color=BLUE, lw=2.4, marker="o", ms=7, mec="white", mew=2)
    ax.set_ylim(0, 5)
    ax.text(centers[0], 4.8, "two years with few measurements go off the top in the lowest and highest bands",
            color="#777777", fontsize=8, va="top")
    ax.set_xscale("log"); ax.set_xticks(centers); ax.set_xticklabels([f"{int(c)}" if c < 1000 else f"{c/1000:.1f}k" for c in centers])
    ax.minorticks_off()
    ax.set_xlabel("frequency band center (Hz)"); ax.set_ylabel("reverberation time (s)")
    ax.set_title("Hall reverberation measured after key releases\n(blue: median over years; gray: each year)")
    save(fig, "reverb")


def fig_parts():
    """Real audio vs the plugin's output and its three parts (C++ engine), a few seconds of a real piece."""
    rows = [r for r in csv.DictReader(open("data/maestro48s/index.csv")) if r["split"] == "validation"]
    r = rows[3]; pid = r["id"]; year = YEAR_OF[pid]
    t0, dur = 20.0, 5.0
    perf = load_performance(f"data/maestro48s/midi/{pid}.midi")
    ev = [(t - (t0 - 2.0), kd, i, v) for t, kd, i, v in perf_events(perf) if t0 - 2.0 <= t < t0 + dur]
    ev = [e for e in perf_events(perf) if e[0] < t0 + dur]                       # full history: correct key/pedal state
    write_events(ev, f"{TMP}/ev.bin")
    yi = YEARS.index(year)
    def render(*flags):
        w = f"{TMP}/r.wav"
        subprocess.run(["cpp/test_core", "plugin/models/ko.bin", "plugin/models/res.bin", f"{TMP}/ev.bin", w, "48000",
                        "--block", "512", "--seconds", str(t0 + dur), "--year", str(yi), *flags], check=True, capture_output=True)
        return sf.read(w)[0][int(t0 * SR):].mean(1)
    full, osc, res1, res0 = render(), render("--osc-only"), render("--res-only"), render("--res-only", "--room", "0")
    real = np.load(f"data/maestro48s/audio/{pid}.npy", mmap_mode="r")
    real = np.asarray(real[int(t0 * SR):int((t0 + dur) * SR)], dtype=np.float64).mean(1) / 32768
    panels = [("Real recording", real), ("Neural Piano (all parts)", full), ("Oscillators: the partials, plus the hall's echo (Reverb 100%)", osc),
              ("Noise network: hammer-and-key branch", res0), ("Noise network: room branch", res1 - res0)]
    fig, ax = plt.subplots(len(panels), 1, figsize=(10, 13), sharex=True, constrained_layout=True)
    for a, (t, x) in zip(ax, panels):
        f, tt, Z = stft(x, SR, nperseg=2048, noverlap=2048 - 240)
        im = a.pcolormesh(tt, f, 20 * np.log10(np.abs(Z) + 1e-12), vmin=-130, vmax=-30, shading="auto", cmap="magma")
        a.set_yscale("symlog", linthresh=200); a.set_ylim(30, 24000)
        a.set_yticks([50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000])
        a.set_yticklabels(["50", "100", "200", "500", "1k", "2k", "5k", "10k", "20k"])
        a.set_title(t); a.set_ylabel("Hz"); a.grid(False)
    ax[-1].set_xlabel(f"seconds (from 0:20 of {r['composer']}, {r['title']}, {year})")
    fig.colorbar(im, ax=ax, label="dB", shrink=0.4)
    save(fig, "parts")


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
    torch.set_num_threads(8)
    net = load_net()
    note = isolated_note()
    fig_partials(note)
    fig_tuning()
    fig_filterbank(net, note)
    fig_frames(net)
    fig_time_code()
    fig_envelopes(net)
    fig_sympathetic(net)
    fig_stereo()
    fig_reverb()
    fig_parts()


if __name__ == "__main__":
    main()
