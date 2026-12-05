"""Turn a MIDI performance into per-sample conditioning features.

Feature layout for each audio sample (N_FEATURES = 88*4 + 3 = 355 floats):

    [  0: 88]  velocity      velocity of the last key-down, /127. Held until the
                             key is hit again. 0 if the key was never pressed.
    [ 88:176]  pressed       1 while the key is held down, else 0.
    [176:264]  t_down        encoded time since the last key-down.
                             1 if the key was never pressed.
    [264:352]  t_up          encoded time since the last key-up.
                             0 while the key is held (so it is continuous at
                             release), 1 if the key was never pressed.
    [352:355]  pedals        sustain (CC64), sostenuto (CC66), soft (CC67), /127.

Time encoding: enc(dt) = min(1, log(1 + dt / 1 ms) / log(1 + 30 s / 1 ms)).
So 0 right at the event, about 0.5 after 50 ms, 1.0 after 30 s.

Timing convention: row i describes the MIDI state at time (start + i) / sr,
i.e. at the moment of audio sample start + i. An event at exactly that time
counts as already happened (t_down == 0 on the onset sample).
"""

from dataclasses import dataclass

import mido
import numpy as np

N_KEYS = 88
LOWEST_PITCH = 21  # A0
PEDAL_CCS = (64, 66, 67)  # sustain, sostenuto, soft (una corda)
N_FEATURES = N_KEYS * 4 + len(PEDAL_CCS)

TIME_UNIT = 1e-3  # seconds
LOG_SCALE = np.log1p(30.0 / TIME_UNIT)

# Slices into the feature vector, for convenience.
VELOCITY = slice(0, 88)
PRESSED = slice(88, 176)
T_DOWN = slice(176, 264)
T_UP = slice(264, 352)
PEDALS = slice(352, 355)


def encode_time(dt):
    return np.minimum(1.0, np.log1p(dt / TIME_UNIT) / LOG_SCALE)


@dataclass
class Performance:
    # Per key: sorted arrays of onset time (s), offset time (s), velocity (0..1).
    onsets: list
    offsets: list
    velocities: list
    # Per pedal: (times, values) step function; values in 0..1.
    pedals: list
    duration: float


def load_performance(path):
    """Parse a MIDI file into per-key note lists and pedal step functions."""
    mid = mido.MidiFile(path)
    notes = [[] for _ in range(N_KEYS)]  # (onset, offset, velocity)
    open_notes = {}  # key -> (onset, velocity)
    pedal_events = {cc: [(0.0, 0.0)] for cc in PEDAL_CCS}

    t = 0.0
    for msg in mid:  # iterating a MidiFile yields delta times in seconds
        t += msg.time
        if msg.type in ("note_on", "note_off"):
            key = msg.note - LOWEST_PITCH
            if not 0 <= key < N_KEYS:
                continue
            is_on = msg.type == "note_on" and msg.velocity > 0
            if key in open_notes:  # close the old note (key-up or re-strike)
                on, vel = open_notes.pop(key)
                notes[key].append((on, t, vel))
            if is_on:
                open_notes[key] = (t, msg.velocity / 127.0)
        elif msg.type == "control_change" and msg.control in pedal_events:
            pedal_events[msg.control].append((t, msg.value / 127.0))

    for key, (on, vel) in open_notes.items():  # notes still held at the end
        notes[key].append((on, t, vel))

    onsets, offsets, velocities = [], [], []
    for key_notes in notes:
        arr = np.array(sorted(key_notes), dtype=np.float64).reshape(-1, 3)
        onsets.append(arr[:, 0])
        offsets.append(arr[:, 1])
        velocities.append(arr[:, 2].astype(np.float32))

    pedals = []
    for cc in PEDAL_CCS:
        arr = np.array(pedal_events[cc], dtype=np.float64)
        pedals.append((arr[:, 0], arr[:, 1].astype(np.float32)))

    return Performance(onsets, offsets, velocities, pedals, duration=t)


def features(perf, start, n, sr):
    """Features for audio samples start .. start+n-1. Returns float32 [n, 355]."""
    t = (start + np.arange(n)) / sr
    out = np.empty((n, N_FEATURES), dtype=np.float32)

    for k in range(N_KEYS):
        on, off, vel = perf.onsets[k], perf.offsets[k], perf.velocities[k]
        if len(on) == 0:
            out[:, k] = 0.0
            out[:, 88 + k] = 0.0
            out[:, 176 + k] = 1.0
            out[:, 264 + k] = 1.0
            continue
        idx = np.searchsorted(on, t, side="right") - 1
        has = idx >= 0
        j = np.maximum(idx, 0)
        pressed = has & (off[j] > t)
        out[:, k] = np.where(has, vel[j], 0.0)
        out[:, 88 + k] = pressed
        out[:, 176 + k] = np.where(has, encode_time(np.maximum(t - on[j], 0.0)), 1.0)
        t_up = np.where(pressed, 0.0, encode_time(np.maximum(t - off[j], 0.0)))
        out[:, 264 + k] = np.where(has, t_up, 1.0)

    for p, (times, values) in enumerate(perf.pedals):
        idx = np.searchsorted(times, t, side="right") - 1
        out[:, 352 + p] = values[np.maximum(idx, 0)]

    return out


# ----------------------------------------------------------------------------
# Batched GPU version. Workers send only the notes that matter for a clip, and
# the features are built on the device.
# ----------------------------------------------------------------------------

def clip_events(perf, t0, t1):
    """Events relevant to the clip [t0, t1), with times relative to t0.

    Returns numpy arrays: on, off, vel [88, E] and ped_t, ped_v [3, P].
    Padding uses time +inf, which is never reached.
    """
    keys = []
    for k in range(N_KEYS):
        on = perf.onsets[k]
        lo = max(np.searchsorted(on, t0, side="right") - 1, 0)
        hi = np.searchsorted(on, t1, side="right")
        keys.append((on[lo:hi] - t0, perf.offsets[k][lo:hi] - t0, perf.velocities[k][lo:hi]))
    E = max(1, max(len(k[0]) for k in keys))
    on = np.full((N_KEYS, E), np.inf, np.float32)
    off = np.full((N_KEYS, E), np.inf, np.float32)
    vel = np.zeros((N_KEYS, E), np.float32)
    for k, (a, b, c) in enumerate(keys):
        on[k, :len(a)], off[k, :len(a)], vel[k, :len(a)] = a, b, c

    peds = []
    for times, values in perf.pedals:
        lo = max(np.searchsorted(times, t0, side="right") - 1, 0)
        hi = np.searchsorted(times, t1, side="right")
        peds.append((times[lo:hi] - t0, values[lo:hi]))
    P = max(len(p[0]) for p in peds)
    ped_t = np.full((len(PEDAL_CCS), P), np.inf, np.float32)
    ped_v = np.zeros((len(PEDAL_CCS), P), np.float32)
    for p, (a, b) in enumerate(peds):
        ped_t[p, :len(a)], ped_v[p, :len(a)] = a, b
    return dict(on=on, off=off, vel=vel, ped_t=ped_t, ped_v=ped_v)


def collate_events(events):
    """Pad a list of clip_events dicts to a common size and stack them."""
    out = {}
    for name, fill in (("on", np.inf), ("off", np.inf), ("vel", 0.0),
                       ("ped_t", np.inf), ("ped_v", 0.0)):
        width = max(e[name].shape[1] for e in events)
        arr = np.full((len(events), events[0][name].shape[0], width), fill, np.float32)
        for i, e in enumerate(events):
            arr[i, :, :e[name].shape[1]] = e[name]
        out[name] = arr
    return out


def features_torch(ev, n, sr, offset=0):
    """GPU features for samples offset .. offset+n-1 of each clip.

    ev: dict of tensors from collate_events (on the target device).
    Returns float32 [B, n, 355], same layout as `features`.
    """
    import torch

    on, off, vel = ev["on"], ev["off"], ev["vel"]
    B = on.shape[0]
    t = ((offset + torch.arange(n, device=on.device, dtype=torch.float64)) / sr).float()
    tk = t.expand(B, N_KEYS, n).contiguous()
    idx = torch.searchsorted(on.contiguous(), tk, right=True) - 1
    has = idx >= 0
    j = idx.clamp(min=0)
    on_j, off_j, vel_j = on.gather(-1, j), off.gather(-1, j), vel.gather(-1, j)
    pressed = has & (off_j > tk)

    def enc(dt):
        return torch.clamp(torch.log1p(dt.clamp(min=0) / TIME_UNIT) / LOG_SCALE, max=1.0)

    one = torch.ones((), device=on.device)
    f_vel = torch.where(has, vel_j, 0.0)
    f_down = torch.where(has, enc(tk - on_j), one)
    f_up = torch.where(has, torch.where(pressed, 0.0, enc(tk - off_j)), one)

    tp = t.expand(B, len(PEDAL_CCS), n).contiguous()
    pidx = (torch.searchsorted(ev["ped_t"].contiguous(), tp, right=True) - 1).clamp(min=0)
    f_ped = ev["ped_v"].gather(-1, pidx)

    feats = torch.cat([f_vel, pressed.float(), f_down, f_up, f_ped], dim=1)  # [B, 355, n]
    return feats.transpose(1, 2)
