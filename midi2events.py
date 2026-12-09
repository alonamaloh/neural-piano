"""Convert a standard MIDI file to the EVT1 events format read by cpp/test_core.cpp (np_bench).

    python3 midi2events.py song.mid song.events.bin

Format (cpp/nn.h read_events, little-endian): "EVT1", int32 count, then per event
double t (seconds), int32 kind (0=note on, 1=note off, 2=pedal), int32 idx, float value.
Note idx is the key number 0..87 (MIDI note - 21); pedal idx 0/1/2 is CC64/66/67;
values are 0..1. Events come out sorted by time, tempo-map aware.
"""

import argparse
import struct

import mido

EVT_ON, EVT_OFF, EVT_PEDAL = 0, 1, 2
PEDALS = {64: 0, 66: 1, 67: 2}  # sustain, sostenuto, soft


def convert(mid_path):
    events = []
    t = 0.0
    for msg in mido.MidiFile(mid_path):  # merged playback stream; msg.time is a delta in seconds
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            idx = msg.note - 21
            if 0 <= idx <= 87:
                events.append((t, EVT_ON, idx, msg.velocity / 127.0))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            idx = msg.note - 21
            if 0 <= idx <= 87:
                events.append((t, EVT_OFF, idx, 0.0))
        elif msg.type == "control_change" and msg.control in PEDALS:
            events.append((t, EVT_PEDAL, PEDALS[msg.control], msg.value / 127.0))
    events.sort(key=lambda e: e[0])
    return events


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mid", help="input .mid file")
    ap.add_argument("out", help="output .events.bin file")
    args = ap.parse_args()
    events = convert(args.mid)
    with open(args.out, "wb") as f:
        f.write(b"EVT1")
        f.write(struct.pack("<i", len(events)))
        for t, kind, idx, value in events:
            f.write(struct.pack("<diif", t, kind, idx, value))
    last = events[-1][0] if events else 0.0
    print(f"{len(events)} events, last at {last:.2f}s -> {args.out}")


if __name__ == "__main__":
    main()
