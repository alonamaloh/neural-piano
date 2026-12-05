# Oscillator vocoder: design sketch

Status: proposal, 2026-12-02. Nothing here is built yet.

## Why

The neural vocoders (gan05, gan48) make the partials of low and middle notes
indirectly, from one resonator per key, and blur them: on the 4 validation
clips, from 0.5 to 4 kHz the lines are 3-4 dB too low above the floor and up
to 50% too wide (2-4 kHz: 20.5 Hz vs. 13.2 Hz real). The ceiling test
(`analysis/osc_ceiling.py`) rebuilt the same clips with steady oscillators,
one per partial with a smooth loudness curve, and got real-recording
sharpness from 1 to 4 kHz (height 20.4 / 21.9 dB vs. 21.2 / 21.7 real; width
13.7-14.6 Hz). Up to 32 partials per key sounded decent; 64 carried all the
energy. Streaming spectrogram inversion (`analysis/invert_test.py`) failed:
the narrow bins can't be steered 2 ms at a time (10 dB off from 100 Hz to
2 kHz).

## Signal model

Per output channel c (L, R):

    y_c(t) = sum over keys k, partials h, strings s of
                 A[k,h](t) * w[k,s] * G[k,h,c] * cos(phi[k,h,s](t) + d[k,h,c])
           + r_c(t)

- Frequency: f[k,h,s] = h * f0[k] * sqrt(1 + B[k] h^2) * 2^(e[k,s] / 1200).
  f0 and B per key, and e (cents) per string, all learned. f0 and B start
  from the fitted tuning (milestone 1), e from about +-1 cent. They can be
  kept per year (MAESTRO used several pianos and tunings).
- Strings: 1 for the lowest keys, then 2, then 3 (as on a grand). Slightly
  detuned strings give the real beating and two-speed decay; the ceiling
  test used one oscillator per partial and fell 2.6 dB short at 0.5-1 kHz,
  probably partly for this reason. w[k,s] is the share of each string; the
  soft pedal (una corda) changes it.
- Partials: h = 1 .. P[k], P[k] = min(32, partials below 20 kHz) to start (a
  setting; 64 if needed). Most bass content above about 5 kHz goes to r.
- Phase: phi advances at f; it resets to a learned per-partial phase at each
  hammer strike (all strings start together). No phase is copied from audio.
- Loudness A[k,h](t): one number per partial every 2 ms (500 Hz), linearly
  interpolated per sample. The same for all strings of the partial.
- Stereo: G is a per-key, per-channel gain that varies smoothly with h; d is a
  per-key, per-channel delay as a phase (d = 2 pi f tau[k,c]), because MAESTRO
  looks like a spaced microphone pair (L/R correlation only 0.26-0.5).
- r_c(t): everything that is not a steady partial: hammer and key noise,
  knocks, pedal and damper sounds, the faint top of bass notes, the noise
  floor. Made by a small neural net (below).

## Who computes what

KeyNet2 (stage 1) already holds most of A: its string bank keeps an energy per
key and partial (sympathetic ringing), with B per key. Changes:

1. Partials: N_PARTIALS 12 -> P[k] (up to 32).
2. Hammer path: besides its relative bin spectrum and knock amplitudes, it
   outputs the struck string's power per partial (P numbers per key). The
   relative bin spectrum stays, as the noise part of the struck key.
3. Outputs, per frame: A^2 = hammer partial power + string-bank power (per
   key and partial), and a residual spectrogram (hammer noise + knocks +
   floor), both stereo.
4. Its training target stays the real 48 kHz stereo bank frames. The
   partials enter the predicted frames as power through the bank's own
   response at their exact frequency, sum over k,h of A^2 |H_bin(f[k,h])|^2,
   plus the residual. That is the power sum KeyNet2 already does, with exact
   frequencies instead of bins.

Residual net (the "vocoder" becomes small): input is the residual
spectrogram, the partials' spectrogram, and onset/velocity flags. Output:
r_c(t), via 3 PQMF sub-bands x 2 channels at 16 kHz steps (the gan48
structure, smaller: no resonators needed, Cs about 64). Trained on the SUM
(oscillators + r) against the real audio, with the gan48 losses plus a
sharpness judge, so it learns to fill only what the oscillators lack.

Fine tuning parameters (string detune e, per-partial phase, stereo delays)
cannot be seen in 2 ms half-semitone bank frames; they are trained with
audio-domain losses: long-window STFT and the judges.

## Playback cost (CPU, real time, 48 kHz stereo)

- Oscillators: one complex multiply per partial per string per sample, plus
  the loudness interpolation and 2 channel gains. A typical passage has
  1,000-3,000 partials that are not silent; heavy pedalling about 10,000.
  10,000 x 48,000 = 0.5 G complex multiplies per second: a few percent of
  one core with AVX2. Partials below about -100 dBFS are switched off.
- Residual net: smaller than gan48's sample-rate part, which already ran
  within budget at 16 kHz steps; int8/int16 later.
- KeyNet2: P outputs per key instead of 12; computed only for keys that
  sound.
- Delay: no new delay (oscillators are causal; PQMF adds 0.65 ms as now).

## Risks

- Crowded middle range: overlapping partials of different keys. The ceiling
  test was 2.6 dB short of real line height at 0.5-1 kHz. To check: 2-3
  strings per note, better tuning.
- Phantom partials (longitudinal string modes) in the bass: either extra
  oscillators at the sums of partial frequencies or left to r.
- Attacks: only as good as the phase reset plus r. The ceiling test's
  attacks were smeared by its 85 ms analysis, so it says nothing here yet.
- The residual net may learn to make blurry partials of its own; the
  sharpness judge and the partials' spectrogram as its input should prevent
  it.
- MAESTRO's pianos and tunings differ by year; tuning per year may be needed.

## Milestones, each with a cheap check

1. Tuning tables (CPU, no training): fit f0, B and string detunes per key
   (and per year) from many isolated, sustained notes in MAESTRO. Check:
   stable across files of the same year; B close to KeyNet2's.
2. Better ceiling test (CPU): tuning from 1, 2-3 strings per note, cap 32.
   Check: 0.5-1 kHz line height reaches the real 19.8 dB.
3. KeyNet2-osc (GPU): the changes above, trained on the 48 kHz stereo frames
   (already precomputed). Check: frame error no worse than KeyNet2 (3.41 dB
   at 16 kHz mono); the resonance tests still pass.
4. Oscillator renderer, PyTorch: render milestone 3's output on validation
   MIDI, oscillators only. Check: line sharpness, listening.
5. Residual net (GPU): trained on the sum against real audio. Check: the
   gan48 scores, line sharpness, listening against the 48 kHz vocoder.
6. C++ engine: oscillator bank + residual net + KeyNet2-osc; real-time
   benchmark on this CPU.

Milestones 1 and 2 need only the CPU, so the 48 kHz vocoder (runs/v48_01)
can keep training as the fallback until milestone 3 needs the GPU.

## Results so far (2026-12-02/03)

Step 1 (`analysis/fit_tuning.py`, `analysis/smooth_tuning.py`): 17,782
isolated notes from the 962 training files. Per-note fit within about 1 cent
(median 11 partials). Tables in `data/tuning/tuning_smooth.npz` (plot:
`data/tuning/tuning.png`): stretch tuning from about -12 cents (A0) to +5
cents (treble); per-year curves within 1-2 cents of the pooled one (up to
about 5 cents in the low bass); B the same in every year, smallest around
G1-C2, 100x larger at the top. Keys from D7 up are extrapolated (too few
isolated notes). KeyNet2's learned B was 1.5-2x too large in the middle.

Step 2 (`analysis/fit_detune.py`, `analysis/osc_ceiling.py` with TUNING /
STRINGS): string gaps measured by a 2-tone fit per partial came out at about
1.5 cents (middle keys) but fell with the partial number, which real detune
should not do. Ceiling test, line height above floor (dB) and width (Hz):

                          0.5-1k        1-2k          2-4k
    real                  19.8 / 12.7   21.2 / 13.7   21.7 / 13.2
    clip tuning, 1 string 18.2 / 13.7   20.4 / 14.2   22.8 / 15.1 (cap 64)
    tables, 1 string      18.2 / 14.6   21.4 / 14.2   22.8 / 16.1 (cap 64)
    tables, 1-3 strings   18.2 / 14.2   20.3 / 15.6   22.4 / 16.6 (cap 64)
    clip tuning, 1-3 str. 17.8 / 14.6   20.3 / 16.6   22.7 / 16.1 (all)

The tables do as well as fitting each clip on its own. Detuned strings made
the lines wider, not sharper (coupled strings partly pull into tune; the
measured gaps are probably too large). Decision: tables, one oscillator per
partial; string detune left as a learnable setting starting at 0.

Step 6 preview (`cpp/osc_bench.cpp`, one core, AVX2, 48 kHz stereo, phasor
rotation, amplitude ramped per 2 ms block): 1,000 oscillators 1.0% of a core,
3,000 3.0%, 10,000 9.8% (0.2 ns per oscillator-sample); |z| drift 1e-7 after
10 s with one renormalization per block.

Step 3 progress (runs/s1_osc_01, KeyNetOsc on 48 kHz stereo, 2 ms frames):
validation 5.46 dB (2k), 3.63 (4k), 3.41 (6k), 3.27 (20k), 3.25 (24k).
Oscillator render (render_osc.py) of the 20k model: partials carry 96-98% of
the predicted power; line height 23.7 / 24.0 / 21.6 dB at 0.5-1 / 1-2 /
2-4 kHz (real 19.8 / 21.2 / 21.7: no noise floor yet), width 12.7-14.2 Hz
(real 12.7-13.7). The loud Chopin clip is 7 dB too quiet.

Step 3 final (runs/s1_osc_01, 60k steps): validation 3.17 dB (2 ms stereo
frames; about 3.06 dB pooled to 5 ms mono-power, vs. 3.41 for KeyNet2 at
16 kHz). Oscillator render: partials carry 97-98% of the power; line widths
match real; the loud Chopin clip is 6.7 dB too quiet.

Stereo (analysis/fit_stereo.py, data/tuning/stereo_phase.npz): the L/R phase
of each partial is consistent within a year (R 0.93 below 250 Hz to 0.5-0.6
above 2 kHz; random would be 0.22) and between files of the same year
(0.98-0.64), but not a single time delay per key, so it is tabulated per
(year, key, partial). R-L level differs by year (2013: -8.7 dB, 2011: +4.3).
With the table in the renderers, chain width went from -16.8 dB to -1.5 dB.

Step 5, first try (runs/res48_01, residual net from scratch, 8k steps): corr
0.700, dB err 4.00 (oscillators alone 5.09), width -1.5 dB, line heights
23.5/25.7/21.1 dB (real 19.8/21.2/21.7); the residual stayed 18 dB below the
oscillators and made no attacks. The old 48 kHz vocoder (runs/v48_01) fed
only KeyNetOsc's residual frames, untrained for this: corr 0.706, dB err 4.01,
heights 21.1/23.4/19.9, with clear attacks (samples/osc_plus_v48/). Next run,
runs/res48_02: residual net started from that vocoder and its judges, fed the
residual frames, fine-tuned on the sum, on top of the per-year-balance
KeyNetOsc fine-tune (runs/s1_osc_02, pan_year).

Step 6 (2026-12-03): cpp/osc48.cpp (+ cpp/nn.h, cpp/qlinear.h), export_osc48.py.
MIDI -> KeyNetOsc -> oscillators + residual vocoder, 2 ms frames, 48 kHz stereo;
matches PyTorch (cpp/models48/check.bin: residual audio within 6e-6 in fp32,
3e-4 in int16; oscillator audio within 2e-5). int16 products (weights per row,
activations per row, Q = sqrt(2^31 / in) so no overflow), kernels chosen at
start-up: AVX2 vpmaddwd (any AVX2 CPU), AVX-VNNI, AVX-512 VNNI (Zen 4,
Ice/Tiger/Rocket Lake); built with -mavx2 -mfma only. One core, 30 s of the
Liszt validation piece (1,636 partials on average):
    fp32           1043 us per 2 ms frame (1.92x real time)
    int16 AVX2      566 us (3.53x)  KeyNetOsc 118, residual 402, oscillators 46
    int16 AVX-VNNI  528 us (3.79x)  KeyNetOsc 110, residual 371, oscillators 46
int16 vs fp32 render: difference -59 dB below the signal.
