# How Neural Piano works

This document explains how Neural Piano turns MIDI (which keys are pressed, how hard, and what the
pedals do) into the sound of a concert grand. It covers what the sound is made of, the two neural
networks, how they were trained, and how the plugin runs them in real time. It assumes some comfort
with sound and programming, but tries to explain every term it uses.

**Contents**

1. [The big picture](#1-the-big-picture)
2. [What a piano sound is made of](#2-what-a-piano-sound-is-made-of)
3. [The training data](#3-the-training-data)
4. [Describing sound to a network: frames and the filter bank](#4-describing-sound-to-a-network-frames-and-the-filter-bank)
5. [From MIDI to network inputs](#5-from-midi-to-network-inputs)
6. [The building block: a gated recurrent layer](#6-the-building-block-a-gated-recurrent-layer)
7. [The tone network (KeyNetOsc)](#7-the-tone-network-keynetosc)
8. [Turning partials into sound: the oscillators](#8-turning-partials-into-sound-the-oscillators)
9. [The noise network](#9-the-noise-network)
10. [Training](#10-training)
11. [The real-time engine and the plugin](#11-the-real-time-engine-and-the-plugin)
12. [Limitations and work in progress](#12-limitations-and-work-in-progress)
13. [Where things are in the code](#13-where-things-are-in-the-code)

---

## 1. The big picture

```
 MIDI ──► tone network ──► loudness of every partial ──► oscillators ──────────────┐
 (keys,    (KeyNetOsc)     of every key, every 2 ms      (88 keys × 32 sines)      │
 pedals)        │                 │                                                │
                │                 └──────────────────► hall's echo ────────────────┤
                │                                     (partials and noise)         ├─► stereo audio
                └──────► noise description ──► noise network ──────────────────────┘
                         (hammer, keys, pedals,     (hammer-and-key branch
                          steady background)         + room branch)
```

A piano note is mostly a set of pure tones, the **partials** of the vibrating string, plus some
noise: the hammer's knock, the key and damper mechanics, and the hiss and air of the hall.
Neural Piano makes these two parts in two different ways:

- **The partials** come from 88 × 32 sine-wave generators (**oscillators**), one per partial of
  every key. They play at precisely measured frequencies. A neural network, **KeyNetOsc**, decides
  how loud each one is every 2 milliseconds. It listens to the keys and pedals, and to the
  partials of the other strings (for sympathetic ringing). The network never draws waveforms,
  only loudness curves, so the pitch is exact by construction.
- **Everything else** (the noise) comes from a second, smaller network that does produce audio
  samples. It's split into a **hammer-and-key branch** and a **room branch**.
- **The hall's echo** is a separate, learned part per recording: a decaying copy of every partial
  and of the noise. The plugin's "Reverb" control scales it, so 0% gives a dry piano.

Both networks were trained on about 205 hours of real recordings with the exact MIDI of each
performance (section 3), first separately and then together, on the final audio (section 10).
They are small enough to run in real time on a laptop CPU: on an x86 desktop the engine runs about
4.8 times faster than real time.

## 2. What a piano sound is made of

The design follows the physics, so it helps to know what's in a piano note:

- **Partials.** A struck string vibrates at many frequencies at once: the fundamental (the pitch
  you hear) and higher partials near 2×, 3×, 4×… that frequency. A piano string is stiff, so its
  partials are slightly *sharper* than exact multiples:
  `f_h = h · f0 · sqrt(1 + B·h²)`, where `h` is the partial number, `f0` the fundamental and `B`
  the string's **inharmonicity** (small, larger for short thick strings). This stretch is part
  of what makes a piano sound like a piano. Neural Piano uses up to 32 partials per key, up to
  20 kHz.
- **Each partial has its own envelope.** It rises with the hammer blow and then decays, at a
  different rate for each partial and key, and it often decays in two stages (fast, then slow).
  When the key is released, a felt damper stops the string within a fraction of a second, unless
  the sustain pedal holds the dampers up. The top keys (above about F♯6) have no dampers at all.
- **Sympathetic ringing.** With the dampers up, undamped strings pick up energy from the
  soundboard at their own partial frequencies, and ring along with what is played. This makes the
  shimmer of pedaled piano sound.
- **Noise.** The hammer hitting the string, the key hitting its bed, the dampers and pedal
  mechanics: short, broadband sounds tied to the moment of each action.
- **The room.** The hall's reverberation (sound bouncing around for 1.5–2.5 seconds), and its
  steady background: ventilation, audience, the microphones' own hiss.
- **The recording.** Microphone placement and the recording chain shape the tone (an
  "equalization" or EQ curve), the left/right balance per note, and the stereo image.

![Spectrum of a real C#3 note](img/partials.png)

*A real note from the recordings (C♯3, 2014). Top: its partials, with dashed lines at exact multiples of the fundamental. The peaks drift steadily to the right of the lines as the partial number grows. Bottom: partials 18–24 sit on the stretched formula (blue), not on the multiples (orange). By partial 24, the partial is 60 cents (more than half a semitone) above the 24th multiple.*

## 3. The training data

The networks learn from **MAESTRO v3**, a public collection of about 200 hours of piano
competition performances (2004–2018). Each was played on a Yamaha Disklavier: a real concert grand
that also records exactly what the pianist did (each key's timing and force, and the pedals) as
MIDI, with an accuracy of a few milliseconds. That gives matched pairs: *this* MIDI produced
*this* audio.

The audio is used at 48 kHz in stereo. The recordings come from 10 different years with different
pianos, halls and microphone setups, so every model part that depends on the recording is learned
**per year**.

A second, smaller collection, the **Saarland Music Data** (SMD: about 5 hours, 50 pieces, also a
Disklavier, recorded closer in a studio), is added as an 11th "year". It shares everything else
with the MAESTRO years and has its own tuning, stereo phase, tone curve and hall. In training it
makes up 20% of the excerpts, about 8 times its share of the audio. The plugin's "Recording" control
chooses which to imitate: "MAESTRO 2004" … "MAESTRO 2018", or "SMD studio".

Several facts were measured directly from the recordings and given to the model as starting
points, instead of being learned from scratch (scripts in `analysis/`, results in `data/tuning/`):

- **Tuning:** for every isolated, sustained note, the frequencies of its partials were found in
  the spectrum, and `f0` and `B` were fitted. Medians over many notes give a tuning table per key
  and year. (Real pianos are not tuned to exact equal temperament: the bass is lowered and the
  treble raised, a "stretched" tuning.)
- **Stereo phase:** for each partial of each key and year, the timing difference between the left
  and the right microphone, measured as a phase difference. It turned out very consistent from
  note to note, so the oscillators reproduce it exactly.
- **Reverberation time:** after key releases with the pedal up and nothing else playing, the
  remaining sound is mostly the hall. Its decay rate gives the reverberation time per frequency
  band and year: 1.5–2.4 seconds from 250 Hz to 4 kHz.

![Measured tuning and inharmonicity per key](img/tuning.png)

*Measured tuning and inharmonicity. Left: the pianos are tuned about 12 cents flat in the low bass and 5 cents sharp in the high treble, compared with exact equal temperament. Above C7 there are too few clean notes to measure, so the curves are extended in a straight line. Right: B grows about fiftyfold from the middle of the keyboard to the top, so treble partials stretch much more.*

![Measured left/right phase of every partial](img/stereo_phase.png)

*The measured left/right phase difference for each key and partial in the 2011 recordings. Neighbouring cells differ a lot, but each cell was consistent from note to note (median consistency 0.9 on a 0–1 scale). The oscillators use this table directly. Gray: not enough clean notes in that year, so a value pooled over the years or taken from neighbouring keys is used instead.*

![Reverberation time per frequency band](img/reverb.png)

*Reverberation time measured after key releases. Across the middle of the range, the halls take about 1.7–2.2 seconds to fall by 60 dB. The bass rings longer.*

## 4. Describing sound to a network: frames and the filter bank

The tone network doesn't work on individual audio samples (48,000 per second per channel). It works
on **frames**: snapshots of the spectrum every 2 milliseconds (500 per second). To compare its
output with real recordings, the recordings are turned into the same kind of frames with a
**filter bank**:

- 228 band-pass filters, 2 per semitone, starting at A0 (27.5 Hz) and reaching about 19 kHz. That
  spacing follows the piano keyboard: each key's fundamental falls on a filter.
- Each filter is a chain of four simple resonators. It only uses past audio (it is **causal**),
  and it rings for the same number of periods at every frequency (**constant Q**): long for low
  frequencies, short for high ones. That matches how hearing resolves time and pitch.
- The output is the **power** (energy per unit time) in each band, averaged over each 2 ms frame,
  and stored as a logarithm, since loudness is perceived roughly logarithmically.

Because the filters' exact frequency response is known, a pure tone of known frequency and power
can be placed into these frames exactly. The tone network uses that to show its partials to the
training loss (section 7).

![Response of nine filter-bank bands](img/filterbank.png)

*The frequency response of nine neighbouring bands around A4. Each band peaks on its own quarter-tone and overlaps its neighbours, so a tone between two bands still shows up clearly in both.*

## 5. From MIDI to network inputs

Every 2 ms, the MIDI state becomes 355 numbers: 4 per key and 3 for the pedals.

| per key | meaning |
|---|---|
| velocity | how hard the key was last struck (0–1) |
| pressed | 1 while the key is held down |
| time since key-down | encoded as `log(1 + t / 1 ms) / log(1 + 30 s / 1 ms)`: 0 at the hit, about 0.5 after 50 ms, 1 after 30 s |
| time since key-up | the same, for the release (0 while the key is held) |

The pedals are sustain, sostenuto and soft (una corda), each 0–1, so half-pedaling is
represented.

The logarithmic time code gives fine detail right after an event, when the sound changes fastest,
and coarse detail later. Since it is computed at the end of each frame, it also tells the network
*where inside* the 2 ms frame a key was struck.

![The time code curve](img/time_code.png)

*The time code. Half of its range covers the first 50 ms after an event, when the sound changes fastest.*

## 6. The building block: a gated recurrent layer

Both networks are built from the same kind of layer, chosen because it runs one step at a time
with a fixed, small amount of work: exactly what a real-time instrument needs.

Each layer keeps a **state**: a set of complex numbers, a memory of the past. At every step:

1. From the current input, the layer computes, per state channel, a **gate** (how much of the old
   state to keep, between 0 and 1) and a new value to add.
2. The state is updated as `state = gate × rotation × state + (1 − gate) × new value`. The
   rotation is a fixed angle per channel, so a channel can ring like a resonator at a set
   frequency, or (angle 0) act as a smooth fader that remembers a level.
3. The layer's output mixes the state back into the main signal, followed by a small two-layer
   network with a gated activation, applied at each step independently.

Because the gate depends on the input, the layer can decide when to remember and when to forget:
hold a decay for seconds, or reset at a new key strike. Training uses a parallel algorithm (a
**scan**) to compute all the steps at once; playing runs the same update one step at a time.

Every block is **causal**: it never looks at the future. So the trained network can run live, as
the MIDI arrives.

## 7. The tone network (KeyNetOsc)

KeyNetOsc has about 470,000 learned numbers (**parameters**). It has three parts.

### 7.1 The hammer path: one small network per key

The same network runs separately for each key that is active (held, or struck within the last
30 seconds). Silent keys cost nothing, and their memory is reset. Its inputs every 2 ms:

- that key's 4 MIDI numbers, the 3 pedals and the key's position on the keyboard;
- a learned code for the key (16 numbers), so the network can treat each key a little differently;
- a learned code for the recording (16 numbers), one per MAESTRO year and one for SMD.

These go through 4 gated recurrent layers (96 channels each). Every 2 ms the hammer path outputs:

1. **The loudness of the key's 32 partials.** These go straight to the oscillators.
2. **A noise spectrum for the key,** per channel (left and right): the hammer and string noise.
   It is drawn with control points every 4 semitones, from 4 semitones below the key's fundamental
   to 74 above, with straight lines between them. Because it is that smooth, it *can't* draw
   sharp pitch peaks: anything pitched has to go through the partials. This is how the design
   keeps pitch in the oscillators and noise in the noise network.
3. **Knock amplitudes:** 8 numbers that scale 8 learned broadband spectra (the "knocks"), shared
   by all keys: the thump of the key bed and the mechanics.

![Partial envelopes of C4 from the tone network](img/envelopes.png)

*What the tone network produces for one note: C4 struck at velocity 76, held 1.5 s, then released. Each partial jumps up at the hammer strike, then decays at its own rate, and the higher partials die away faster. At the release the damper drops the partials by about 30 dB within 0.1 s. This is the dry sound: the hall's echo is a separate part (section 7.4) and isn't shown.*

### 7.2 The body path: the pedals

A second, smaller network (2 layers, 32 channels) sees only the 3 pedals and how fast they change.
It drives the same 8 knock spectra: the noise of the pedal mechanism and the dampers lifting and
falling.

### 7.3 The string bank: sympathetic ringing

The string bank models all 88 × 32 partials as small energy stores:

- Every 2 ms, each store receives energy from the **soundboard**: the total sound of the previous
  frame (the noise, the knocks and all the partials) at that partial's frequency. It doesn't
  receive its own contribution, so a partial doesn't feed itself.
- How much it receives (one learned number per key and partial) and how fast it loses energy
  depend on the damper: two learned decay times per partial, one with the damper on the string and
  one with it lifted. The damper is lifted while the key is held or the sustain pedal is down. The
  pedal is read through a smooth learned curve, so half-pedaling gives a partial lift. The top
  keys, which have no dampers, always use the free decay.
- The energy stored is added to the partial's loudness, so the oscillators play it.

Pressing the pedal and playing a chord then makes the other strings ring along at their own
partials, as in a real piano.

![Sympathetic ringing with and without the pedal](img/sympathetic.png)

*The string bank at work: a C major chord is held for 0.3 s, and the plot shows the total sound of the 84 strings that were *not* played. With the pedal up (gray), they pick up a little energy while the chord sounds, then their dampers silence them. With the pedal down (blue), they keep ringing along, about 33 dB louder after one second and 40 dB louder after two.*

### 7.4 Tuning, stereo and the recording

- **Partial frequencies** come from the measured tuning tables (per key and year) and the
  inharmonicity formula, with a small learned correction per key.
- **Left/right level:** a learned gain per key and channel, a correction per partial, and a
  per-year balance (the microphones moved between years).
- **Year EQ:** a learned tone curve per year and channel over the 228 frequency bands. It applies
  to the noise and, at each partial's own frequency, to the partials.
- **Steady floor:** a learned constant spectrum per channel: the recordings' background (hiss,
  hum, air). It becomes the input of the room branch of the noise network.
- **The hall (dry and wet):** the network produces a *dry* piano. The hall's echo is modeled
  separately, per recording and channel, by two learned curves over frequency: how long the hall
  rings (its reverberation time, starting from the measured ones) and how loud its echo is. For
  each frequency band, the echo's energy builds up from everything played (partials and noise)
  and decays at the hall's rate. The echo levels were checked against the real halls after key
  releases and corrected per year; they now agree within about 1–2 dB.

### 7.5 How the tone network is trained

The network's output for each frame is turned into a predicted spectrogram frame:

- each partial's power, spread over the filter-bank bands with the filters' exact response at its
  frequency (a pure tone at 440 Hz shows up mostly in the 440 Hz band, a little in its
  neighbours);
- plus the noise spectra, knocks and floor;
- with the year's EQ applied.

This is compared with the filter-bank frames of the real recording. The loss is the average
absolute difference in log power per band, plus a term for the energy of each octave band. On
held-out recordings the error is about 3.2 dB per band and frame. This is the first stage; the
network is then trained further on the final audio, together with the noise network (section 10).

Training on frames instead of audio has a big advantage. The network is judged on *how much*
energy is at each frequency, not on matching the exact waveform, which is unpredictable anyway.
The exact waveform is the oscillators' job.

![Real filter-bank frames vs the tone network's prediction](img/frames.png)

*Five seconds of a held-out recording (Scriabin, *Fragilité*, 2009), as filter-bank frames. Top: the real recording. Bottom: the tone network's prediction from the MIDI alone. The partials, their decays and the attacks line up. The real recording has more diffuse energy between the partials and in the low bass: that's the noise and the hall.*

## 8. Turning partials into sound: the oscillators

For each of the up to 88 × 32 = 2,816 partials, an oscillator produces a sine wave at the partial's
frequency, in both channels:

- **Amplitude:** the tone network gives a power per frame; the oscillator's amplitude is its
  square root (times a fixed scale). Within each 2 ms frame, the amplitude moves in a straight
  line from the previous frame's value to the new one, so there are no steps or clicks.
- **Phase:** each oscillator is a rotating complex number, multiplied every sample by a fixed
  rotation. Once per frame it is recomputed exactly in double precision, so tiny rounding errors
  never build up into pitch drift, however long a note is held.
- **Stereo:** the right channel's phase is offset from the left's by the measured stereo phase of
  that key, partial and year (section 3). This reproduces the real microphones' stereo image of
  each note, which a simple left/right gain can't do.
- Partials above 20 kHz or above half the sample rate are skipped.
- **The hall's echo of the partials** is a second oscillator per partial, at the same frequency,
  whose loudness follows the hall's echo of that partial (section 7.4). It starts at a random phase,
  which drifts very slowly, and is independent between left and right, like sound arriving from all
  directions in a hall.

The tone network decides only loudness, and the frequencies come from measurements. So the
oscillators' pitch is always exact and stable, and a note held for 30 seconds sounds as clean as a
short one. A network that generates waveforms directly has trouble guaranteeing that.

## 9. The noise network

Everything the oscillators can't produce is made by the noise network. During training it is
called the **residual**: what remains of the real recording after the partials. The tone network
already describes this noise as frames (noise spectra, knocks, floor). The noise network turns
those frames into actual audio, with the fine time structure that frames can't capture (the
sharpness of a hammer's click). It has two branches.

### 9.1 The hammer-and-key branch

This is a small **neural vocoder**: a network that turns frame descriptions into audio samples
(about 630,000 parameters).

- **Input:** the tone network's noise frames for both channels (key noise and knocks, with the
  year's EQ), plus random numbers as a source of noise.
- **Frame part:** 3 gated recurrent layers (96 channels) at 500 frames per second.
- **Sample part:** 4 gated recurrent layers (64 channels) at 16,000 steps per second. Each step
  outputs 6 numbers: 3 frequency **sub-bands** (0–8, 8–16 and 16–24 kHz) for each of the 2
  channels.
- **Joining the sub-bands:** a fixed filter bank (a **PQMF**, pseudo-quadrature mirror filter
  bank) combines the three 16 kHz sub-band signals into one 48 kHz signal per channel. Running the
  network at a third of the final rate makes it three times cheaper.
- **Gate:** the output is multiplied by a learned gate that opens with the energy of the input.
  When no key or pedal is moving, the branch is meant to fall silent.

### 9.2 The room branch

The steady background doesn't need fine timing, so it doesn't need a sample-rate network at all
(about 38,000 parameters):

- A fixed set of 24 band-pass filters, spaced evenly in pitch from 40 Hz to 22 kHz, shapes
  random noise into 24 bands per channel, each band with its own independent noise (so their
  powers add smoothly).
- A small network running every 2 ms sets the level of each band. Its inputs are the tone
  network's steady floor and the music's loudness per octave, smoothed over about 200 ms. So the
  background can swell slightly with loud passages, as a real hall's does.

The plugin's **"Room & noise"** control turns the steady background down, from 100% (as learned)
to 0 (silent), and leaves each note's key and hammer noise alone. It scales the room branch, and
it also gates the hammer-and-key branch with the MIDI: that branch stays at full level for 60 ms
after every key strike, key release and pedal change, then fades over about 60 ms. Training alone
couldn't keep the two branches strictly apart (the hammer-and-key branch tends to pick up some of
the background), so the gate makes the control reliable whatever the networks do.

**The hall's echo of the noise** (the thud and the action, reverberating in the hall) is made the
same way as the room branch's sound: the echo's energy per frequency band (section 7.4) sets the
level of 24 bands of independent noise.

![Real audio vs Neural Piano and its three parts](img/parts.png)

*The same five seconds as rendered by the plugin's engine, taken apart (rendered from the same MIDI). The oscillators (with the hall's echo) carry the pitched content. The hammer-and-key branch makes the short broadband bursts at each note. The room branch makes a steady background, including the faint hum lines of the hall.*

### 9.3 How it was trained

The noise network is trained on audio. The oscillators play the partials and the hall's echo, the
noise network adds its output, and the sum is compared with the real recording:

- **Spectral losses:** differences between the magnitude spectra of the generated and the real
  audio, at several time–frequency resolutions, for left, right, their sum (the center) and their
  difference (the stereo width).
- **Judges** (adversarial training, as in the HiFi-GAN and UnivNet vocoders): small networks
  trained at the same time to tell real from generated audio. The noise network is trained to
  fool them, which pushes it toward sounding natural, beyond what spectral averages capture.
- **An over-production penalty:** extra cost wherever the generated audio is more than 3 dB louder
  than the real one, weighted mostly above 2 kHz. Without it, the networks added too much bright click and hiss at the attacks.
- **An attack loss:** the first 30 ms after every key strike compared with a short (5 ms) window.
  With only the long windows above, a hammer click lasting a few milliseconds barely counts.

It was built up in steps: a single-branch noise network, a two-branch version distilled from it,
and then training against the real recordings, at first with the tone network fixed and finally
together with it (section 10).

## 10. Training

A summary of the whole process (all on one 12 GB GPU):

1. **Data preparation.** MAESTRO and SMD are converted to 48 kHz stereo, and their filter-bank
   frames are computed once and stored.
2. **Measurements.** Tuning, stereo phase and reverberation tables (section 3).
3. **Tone network, on frames** (section 7.5): random 6-second excerpts in small batches, starting
   each excerpt with a 1.5-second "burn-in" period whose output is not scored, so the network's
   memory is in a realistic state. Then the same with the hall made separate (dry partials plus a
   learned echo), and with SMD added.
4. **Noise network, on audio,** with the tone network fixed (section 9.3).
5. **Both together, end to end.** The oscillators and the hall's echo are differentiable, so the
   audio losses of section 9.3 also train the tone network: it learns from the final sound, attacks
   and decays included, not only from frames. A small weight on its old frame loss keeps it
   anchored. To fit in memory, the oscillators' waveforms are recomputed during the backward pass
   instead of being stored. Two rounds of about 3 hours each; the second added the attack loss.
6. **Checks** on held-out recordings, among them: how well the full plugin's spectrogram follows
   the real recording, partial levels of isolated notes, the attack noise in the first 80 ms, the
   hall's level after releases, and the separation of the "Room & noise" control. Listening tests
   use renderings scaled to the real recording's perceived loudness.
7. **Export.** `export_osc48.py` writes both networks into two binary files (`plugin/models/ko.bin`
   and `res.bin`), with every recording's tables. A reference output computed in PyTorch checks
   that the C++ engine reproduces the networks.

Design decisions and experiment results are logged in `design/research_plan.md` and
`design/oscillator_vocoder.md`.

## 11. The real-time engine and the plugin

The plugin runs a C++ reimplementation of both networks (`cpp/engine48.h`). It uses no
machine-learning library, which keeps it small and its timing predictable.

**Every 2 ms (96 samples at 48 kHz), the engine:**

1. Applies the MIDI events that arrived (key presses, releases, pedal changes) and computes the 355
   input numbers.
2. Runs the tone network one step: the hammer path for each active key, the body path, the string
   bank.
3. Runs the noise network's two branches for 96 samples.
4. Runs the oscillators for 96 samples, and the hall's echo (of the partials and of the noise).
5. Adds it all up. The oscillators and the room branch are delayed by 31 samples (0.65 ms) to line
   up with the hammer-and-key branch, whose sub-band filters need that much time.

**Speed.** On an x86 desktop the engine runs about 4.8× faster than real time: per 2 ms frame, the
tone network takes about 0.13 ms, the noise network 0.15 ms, and the oscillators with the hall's
echo 0.14 ms. Apple silicon runs a different code path (below); the cloud builds' speed test on a
small virtual Mac gives about 1.3× real time, and a real M-series Mac is faster. The main techniques:

- **Vector instructions:** most of the work is matrix multiplications, done 8 numbers at a time
  with AVX2 instructions on Intel/AMD processors. On Apple silicon the same code runs through
  SIMDe, a library that translates these instructions to ARM's NEON instructions, plus a few
  kernels written directly for NEON.
- **16-bit integer arithmetic** for the largest matrix multiplications on Intel/AMD, where it is
  faster (the processor is detected at start-up). On ARM, 32-bit floating point is faster and is
  used instead.
- **Only active keys are computed.** The cost grows with the number of sounding keys, and a
  silent piano costs very little.
- **No memory is allocated while playing,** so the audio thread never waits on the operating
  system.

**The plugin** (built with the JUCE framework; AU, VST3 and a standalone app) wraps the engine:

- It passes MIDI events to the engine with their timing.
- The engine always runs at 48 kHz. If your session runs at another rate, a high-quality
  resampler converts the output (windowed sinc interpolation, 32 taps).
- It reports its latency to the host (0.65 ms plus the resampler's 0.33 ms), and the host
  compensates for it.
- **Controls:** Recording (which recording's tables the engine uses; switching doesn't allocate
  memory), Volume, Room & noise, and Reverb (0–150%, default 100%).
- Both model files are embedded in the plugin itself, so there are no separate files to install.

## 12. Limitations and work in progress

Measured on held-out recordings, with renderings matched to the real recordings' loudness:

- **The first 10 ms of an attack** (the hammer's "tock") is still too weak in its low part
  (125–500 Hz, about 10 dB), most audibly in the treble. From 10 ms on, the thud matches.
- **Treble partials** above the fundamental are 3–8 dB too strong: the treble is too bright.
- **The steady background** is 3–8 dB quieter than in the recordings, and rumble below 40 Hz is
  missing.
- **Dynamics:** loud passages come out somewhat quieter than they should, by about 2 dB for every
  10 dB of loudness.
- **A few halls:** MAESTRO 2013 still reverberates too much in the low mid range (up to about 6 dB
  at 250–500 Hz), and 2015 by about 3 dB.
- **Not modeled:** "phantom" partials (extra tones at the sums of partial frequencies, from the
  strings' tension changing in loud bass notes), the longitudinal vibration of the strings, the
  slight pitch glide of a loud note as it settles, and the beating between the 2–3 strings of a
  note.

## 13. Where things are in the code

| file | what it holds |
|---|---|
| `midi_features.py` | MIDI → the 355 input numbers (section 5) |
| `logbank.py` | the filter bank (section 4) |
| `model.py` | the gated recurrent layer and the scan (section 6) |
| `keynet_osc.py` | the tone network (section 7) |
| `stage1.py` | training the tone network on frames |
| `resid2.py`, `gan48.py`, `gan.py`, `pqmf.py` | the noise network, its losses and judges (section 9) |
| `train_resid2.py`, `train_resid48.py` | training the noise network on audio, and both networks end to end (`--train-tone --joint`) |
| `room_render.py` | the hall's echo, as rendered in training (partials and noise) |
| `export_osc48.py` | writes the model files for the C++ engine |
| `analysis/` | the measurements of section 3, and the evaluation tools of section 10 (`osc_compare.py`, `note_compare.py`, `attack_noise_shape.py`, `hall_level.py`, `separation_test.py`, `loudness.py`, …) |
| `cpp/engine48.h` | the real-time engine (section 11) |
| `cpp/plugin_core.h` | resampling, MIDI handling and latency for the plugin |
| `plugin/` | the JUCE plugin |
| `design/` | design notes and the experiment log |
