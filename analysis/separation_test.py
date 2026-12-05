"""Separation test for the "Room & noise" control (item 2 of design/research_plan.md).

Renders isolated notes (C2, C4, C6 at velocities 30/70/110, each held 0.5 s, 3 s apart, no pedal)
with the C++ engine, residual only (oscillators muted), at Room & noise 100% and 0%, and compares:
  attack: residual energy in the first 80 ms after each onset (hammer and key noise)
  background: residual energy 2.0-2.8 s after each onset (keys long released: hiss and air)
Pass: background drops >= 10 dB at 0% while attacks change by <= 1 dB.

    python3 analysis/separation_test.py MODEL_DIR [MODEL_DIR ...]   (each with ko.bin and res.bin)
"""
import os, subprocess, sys
import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from export_chain import write_events, EVT_ON, EVT_OFF

TMP = os.environ.get("CLAUDE_JOB_DIR", "/tmp") + "/tmp/septest"
GAP, HOLD = 3.0, 0.5


def make_events(path):
    ev, onsets, t = [], [], 0.5
    for key in (36, 60, 84):
        for vel in (30, 70, 110):
            ev.append((t, EVT_ON, key - 21, vel / 127)); ev.append((t + HOLD, EVT_OFF, key - 21, 0.0))
            onsets.append(t); t += GAP
    write_events(ev, path)
    return onsets, t + 1.0


def level(x, segs):
    return 10 * np.log10(np.mean([np.mean(x[a:b] ** 2) for a, b in segs]) + 1e-20)


def main():
    os.makedirs(TMP, exist_ok=True)
    evp = f"{TMP}/events.bin"
    onsets, dur = make_events(evp)
    sr = 48000
    att = [(int(o * sr), int((o + 0.08) * sr)) for o in onsets]
    bg = [(int((o + 2.0) * sr), int((o + 2.8) * sr)) for o in onsets]
    for d in sys.argv[1:]:
        out = {}
        for room in (1.0, 0.0):
            wav = f"{TMP}/{os.path.basename(d.rstrip('/'))}_room{int(room*100)}.wav"
            subprocess.run([f"{ROOT}/cpp/test_core", f"{d}/ko.bin", f"{d}/res.bin", evp, wav, "48000",
                            "--block", "512", "--seconds", str(dur), "--res-only", "--room", str(room)],
                           check=True, capture_output=True)
            x = sf.read(wav)[0].mean(1)
            out[room] = (level(x, att), level(x, bg))
        da, db = out[0.0][0] - out[1.0][0], out[0.0][1] - out[1.0][1]
        ok = db <= -10 and abs(da) <= 1
        print(f"{d}: attacks {out[1.0][0]:6.1f} -> {out[0.0][0]:6.1f} dB ({da:+.1f}); "
              f"background {out[1.0][1]:6.1f} -> {out[0.0][1]:6.1f} dB ({db:+.1f})  => {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
