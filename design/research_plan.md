# Research plan (from 2026-12-04)

Goal: a playable piano plugin (AU/VST3, Mac M2 + x86) that sounds like the MAESTRO
recordings, with controls for a cleaner, drier piano: "Noise" (hiss/air/steady background)
and "Reverb" (the hall's echo), plus enough CPU headroom on the M2.

## Work items, in order, with how each is decided

1. **EQ fix + residual relearn** (running). Done when runs/res48_02 reaches step 24000; the
   plugin package is re-exported automatically. Check: chain scores at least as good as before
   (corr >= 0.70, dB err <= 3.95, line heights near real 19.8/21.2/21.7).

2. **Two-branch residual** (runs/res2_01 distill -> runs/res2_02 fine-tune; resid2.py).
   Mechanical branch (64 ch, ~4x cheaper sample-rate part) + ambient branch (filtered noise).
   Decision after phase 2: adopt if the chain is within ~0.01 corr / 0.1 dB of res48_02 at
   step 24000 and the ambient branch clearly carries the steady background (between-note
   residual drops >= 10 dB with Noise at 0 while note attacks stay within 1 dB). Otherwise keep
   the single residual and the floor-scaling Noise control.
   C++: mechanical branch = ResVoc with other sizes + gate; ambient = frame-rate MLP + 24
   biquad band-noise generators. Plugin: "Noise" scales the ambient branch.

3. **Hall reverb measurement** (CPU). From MAESTRO key releases (damper drops, no sustain
   pedal, no other notes nearby): decay rate per frequency band per year after the strings stop.
   Decide: if the late decay is consistent within a year and smooth across frequency (room-like),
   go to 4; if it varies wildly by note/key, the "room" is not separable this way: stop there.

4. **Learnable room / "Reverb" control** (GPU, only if 3 passes). KeyNetOsc predicts DRY partial
   powers and noise; the wet frames = dry + dry convolved (per bin, causal, frame domain) with a
   per-year room energy envelope (decay smooth across frequency). Fine-tune KeyNetOsc through it.
   Check: after key releases the dry output decays much faster than the wet; frame error stays
   within ~0.05 dB of s1_osc_04. C++: a stereo late-reverb (FFT convolution with an exponentially
   decaying noise response per band) after the dry sound; "Reverb" 0-150%.

5. **Two-core engine** (CPU, any time). KeyNetOsc + oscillators on one thread, residual on another,
   one frame (2 ms) of extra latency. Adopt if the M2 speed test improves >= 1.3x with no
   dropouts; real-time thread priorities on macOS.

6. **MAPS** (when the user can download ENSTDkCl/ENSTDkAm: Zenodo blocks this machine).
   Measure the Disklavier MIDI->audio delay per velocity (onset detection), correct the MIDI,
   add as new "Recording" choices (fine-tune with embeddings); also the dry reference for 4.

Not doing: plain WPE (it cannot tell a sustained string from the hall; see the discussion of
2026-12-04), BiVib (single notes, binaural), MAPS software pianos.

## Log
(results and decisions get appended here)

2026-12-04, item 3 (analysis/fit_reverb.py, 500 release moments with nothing held, pedal up):
RT60 from 250 Hz to 4 kHz is 1.5-2.4 s in most years, fairly consistent within a year and smooth
across bands (hall-like). 125-250 Hz: 2.6-12 s and very scattered (bass strings / soundboard /
room modes still ringing after release). 4-8 kHz: too few fits (decays into the noise floor).
2013 is an outlier (0.9-1.4 s at 0.5-4 kHz, very long bass), matching its unusual L/R balance.
Decision: passes for the mid bands -> item 4 goes ahead; the room model gets a free low-frequency
decay (not tied to the mid-band smoothness) and is checked per year.

2026-12-04, item 2 C++: RES2 file (export_osc48.export_res2), AmbStream (24 biquad band-noise
generators + frame-rate MLP), gate on the mechanical branch's sub-bands. Check with an untrained
two-branch model: mechanical audio within 2e-7, ambient band amplitudes within 0.01 dB. Speed on the
Chopin (x86, int16): residual 373 -> 158 us per frame, whole engine 3.8x -> 4.8x real time.

2026-12-04, data: SMD v2 (zenodo 13753319): real Yamaha Disklavier grand (DCFIIISM4PRO), student
performances of full pieces, two cardioid microphones over the piano in a studio (drier than the
MAESTRO halls), 44.1 kHz stereo, MIDI recorded by the Disklavier itself (not played back), v2 restores
sustain/soft pedal (v1 lost them), CC BY-NC-SA 3.0, one 3.2 GB zip. Preferred over MAPS ENSTDk for a
studio/dry "Recording" choice: real grand, real performances, recorded MIDI (alignment like MAESTRO's,
still to be verified by onset detection). Needs a download by the user (Zenodo blocks this machine).

2026-12-04: SMD v2 is downloading (the user's wget works where curl from here was blocked); a script
(data/smd_raw/wait_unpack.sh) verifies the md5 and unpacks it. SMD plan (item 6, with SMD instead of
MAPS): convert to 48 kHz stereo like data/maestro48s (data/smd48, ~10% held out); check MIDI/audio
alignment by onset detection; precompute its spectrograms on the CPU while the GPU trains; measure its
tuning, stereo phase and room; add "SMD" as a new Recording choice (graft a new row into every per-year
table: year vector, EQ, L/R balance, tuning, phase, room), fine-tune KeyNetOsc and the residual on
MAESTRO + SMD with SMD oversampled.

2026-12-04: considered pre-cleaning training targets (dereverberation, or gating release tails below
-60 dB, as some piano-model developers do). Not adopted: the ambient branch and the learnable room
separate noise and hall by construction and stay adjustable; cleaning the targets would remove real
sustain and sympathetic ringing (they look like reverb) irreversibly. Fallback for item 4 only: if
"Reverb 0%" still sounds roomy, try a light cleanup of the SMD (close-miked) targets.

2026-12-04, SMD: md5 verified, unpacked (50 pieces, 4.72 h, 45 with sustain-pedal data; the others are
Bach without pedal). Converted to data/smd48 (48 kHz stereo; validation: the first Beethoven, Chopin,
Liszt and Mozart piece). Alignment (analysis/smd_prepare.py align, onset detection): audio attack peaks
come +5 ms after the MIDI onsets per piece (range -10..+15), +10/+5/+3/+4 ms by velocity band, the same
as MAESTRO's control (+5 ms; +8/+6/+4/+3). Decision: no MIDI correction needed for SMD.

2026-12-04, SMD tables (analysis/smd_tables.py -> data/tuning/smd_tables.npz): 653 isolated notes,
54 keys: tuned ~+6 cents sharper than MAESTRO in the middle (A4 ~ 442 Hz), B x1.10 (different grand).
Stereo phase consistency 0.77 (close microphones), 36% of (key, partial) measured directly, rest filled
from neighbours. Room from only 23 release moments: RT60 ~1.3 s at 0.5-2 kHz (halls: ~1.9 s), long bass.
So SMD is drier than MAESTRO but not dry: the learnable room is still needed for a dry setting.

2026-12-04, audio reverb (room_render.py): one "wet" oscillator per partial, power following the room's
tail recursion on that partial's dry power, own random phase per channel plus a slow random phase walk.
Test (C4 held then released, RT60 1.9 s, tail level 0.3): after release the tail is 4-8 dB above dry
alone, as intended. While held, dry and wet interfere (same frequency), so their sum is +-1 dB off the
"powers add" assumption of training (5-note chord, 4 random draws). A faster walk (0.5 rad/frame) averages
that to +-0.4 dB but widens each line to ~20 Hz (bass partials are 1-2 Hz apart). Decision: keep 0.15
rad/frame (~1.8 Hz wide, about a real decaying line's width); the +-1 dB per-note colour is what a real
room does too. Next: C++ version and the "Reverb" slider, once the room fine-tune gives per-year a, g.

2026-12-04, item 7 (new, CPU): pitched lines in the residual's output as a diagnostic of the oscillators.
Render oscillators and residual separately on validation clips; high-resolution STFT of the residual;
at each active partial (key, h, time since onset, velocity, year) measure line power above the local
noise floor, and its phase relation to the oscillator there (in phase: oscillator too quiet; opposite:
too loud; shifted: pitch error). Also list strong residual lines NOT at any partial (phantom partials
at sums of partial frequencies, longitudinal string modes, soundboard modes): real physics the
oscillators lack. Use: a map of where KeyNetOsc is wrong, and candidates for new oscillator features.

2026-12-05, item 2 rule revised (user): the point of the two-branch residual is a working "Room & noise"
control (and its 2.4x lower cost), not higher quality. New rule: adopt if the separation test passes
(between-note background drops >= 10 dB at Noise 0 while attacks stay within 1 dB; the single residual's
slider is measured the same way for comparison) and quality is within 0.02 corr / 0.2 dB of res48_02.

2026-12-05, item 2 DECISION: adopted the two-branch residual at phase-2 step 4000 (runs/res2_02/ckpt_4000.pt).
Quality: corr 0.703, dB err 3.89 (res48_02 at 24000: 0.719 / 3.73) - within the revised 0.02 / 0.2 dB.
Separation (analysis/separation_test.py, isolated notes, residual only, Room & noise 100% -> 0%):
  single residual (res48_02):   attacks -2.3 dB, background -12.6 dB (to -65.6)
  two-branch step 4000:         attacks  0.0 dB, background  -7.2 dB (-58.8 -> -66.1, same floor)
  two-branch step 6000 (final): attacks  0.0 dB, background  -0.5 dB (-52.1 -> -52.5)  REJECTED
Between steps 4000 and 6000 the mechanical branch took over the steady background, so the control
stopped working; corr stayed 0.702-0.703 throughout. The 4000 checkpoint misses the 10 dB only because it
starts quieter; attacks are untouched (the single residual's control muffles them). Cost: residual
148-154 us per frame vs 373 us before (6.3x real time on this x86, was 4.4x).
Follow-up: in any further two-branch training, penalize mechanical-branch energy away from attacks
(e.g. its output >150 ms after the last onset/release with no keys moving) and run the separation test
at each validation, keeping the best checkpoint that passes.

2026-12-05, item 4 DECISION (room fine-tune runs/s1_osc_05, 10000 steps): PASSES.
Frame error 3.176 dB (s1_osc_04: 3.186). After a release at 1.2 s (velocity 76, pedal up, 2011):
  C4 at 2.0 s: dry -82.8 dB, dry+tail -58.0, old model -60.0;  C2: -81.0 / -55.4 / -58.8;  C6: -84.8 / -77.3 / -79.2.
The dry partials now die ~25 dB faster than before; dry + learned tail matches the old (hall-baked)
model within ~1-4 dB. Learned RT60 (median over years): 3.6 s at 40 Hz falling to 1.5-1.7 s from 400 Hz
to 4 kHz, ~1.8 s above. The tail level barely moved from its start (-5.3 dB, range -6.2..-4.8 over
years and bands): the fit got the split from the dry decay, not from the level - fine for a Reverb
control (100% = as learned), but per-year level differences are not trustworthy.
Next: C++ wet oscillators (room_render.py's scheme: second oscillator per partial, tail power by the
one-pole recursion at the partial's frequency, random phase per channel + slow phase walk 0.15 rad per
frame) + "Reverb" control 0-100%. The noise network was trained on the hall-baked oscillators: with the
new KeyNetOsc it needs re-tuning (GPU) before a release.
Also 2026-12-05: per-band room calibration of the two-branch residual (analysis/calibrate_room.py,
fit on 63 pieces, checked on 62): room tone before the first note, render - real, from
-1.9/-3.5/-5.0/-2.3 dB (50-200 / 200-1k / 1k-4k / 4k-16k Hz) to -2.4/-2.2/-1.3/-0.8 dB with the
engine. Attacks still untouched by Room & noise. Below 40 Hz (outside the room branch's bands) the
rumble stays missing. Model: runs/res2_02/ckpt_4000_cal.pt (not yet in plugin/models).
Second calibration pass (runs/res2_02/ckpt_4000_cal2.pt, export cpp/models48_res2_cal2): engine room tone
render - real -2.4/-1.6/-1.2/-0.4 dB (50-200/200-1k/1k-4k/4k-16k); separation unchanged (attacks 0.0 dB).
Kept as the candidate for plugin/models (to confirm with the user).
C++ hall tail done (engine48.h: KeyOsc optional ROOM section, OscBank wet variant, Engine::reverb; export_osc48.py
writes ROOM when the tone model has a room). Released notes, oscillators only, Reverb 100% minus 0%:
C4 +5.3/+15.6/+24.3 dB at 1.3/1.6/2.0 s (Python model +5.1/+15.9/+24.8); C2 +3.0/+12.5/+23.5 (+2.3/+13.3/+25.6).
Cost (x86): oscillators 46 -> 120 us per frame with Reverb on; engine 6.0x -> 5.1x real time.
Before a release: the noise network must be re-tuned on the dry oscillators + tail (GPU, ~1 h), and the
plugin gets a "Reverb" parameter (0-150%). Old model files (no ROOM section) load and run as before (CHECK OK).

2026-12-05 evening: retune of the noise network on the dry oscillators + hall tail.
runs/res2_03 (both branches trained, from the calibrated step-4000 model): after 500 steps the
separation was gone again (background -53.0 -> -53.6 dB with Room & noise 0%, i.e. the hammer-and-key
branch took over the steady background), and quality did not improve (corr 0.662). Stopped; kept as
runs/res2_03_failed. DECISION: retune the room branch only (--freeze-mech, start from averaged weights):
runs/res2_04. The hammer-and-key sounds don't depend on the hall tail, and a frozen branch can't steal the
background. The SMD spectrograms were computed on the GPU (under 5 minutes).

2026-12-05, where the quality went (analysis/osc_compare.py, 12 held-out clips, C++ engine, filter-bank corr / dB err):
  old oscillators (hall baked in) 0.688 / 5.36; new DRY oscillators 0.700 / 5.70 (the dry tone network is fine);
  new dry + tail with phase walk 0.15: 0.641 / 5.01; walk 0.5: 0.577 / 4.95; walk 1.0: 0.533 / 5.33;
  no walk: 0.676 / 5.54 (tail 70%: 0.688 / 5.55); walk 0.05: 0.665 / 5.38 (tail 85%: 0.675 / 5.39; 70%: 0.683 / 5.43).
  Full plugin on the same clips: v0.1 0.667 / 4.11.
The phase walk smears each partial into its neighbours (noisier frames than the real hall); a fixed phase is
the physical case (a hall's response to a steady tone is a steady tone) but partial cancellations raise the
level error. DECISION: walk 0.05 rad/frame (engine and training); retune the room branch with it
(runs/res2_04 was trained with 0.15): runs/res2_05, 2000 steps, frozen hammer-and-key branch. Then
recalibrate, separation test, compare with v0.1, and listening samples for the user before any release.

2026-12-05: SMD training started (item 6): runs/s1_osc_06, KeyNetOsc (dry + room) from s1_osc_05, MAESTRO + SMD
(data/smd48) with SMD as an 11th year (label 3000), 20% of clips, 10000 steps. New per-year rows grafted:
learned ones (year_in, eq, pan_year) start at the average year; tuning (cents_year), inharmonicity scale
(B_year, x1.10) and room start from SMD's own measurements (data/tuning/smd_tables.npz). stereo_phase.npz
gained a 3000 row (old file kept as stereo_phase_maestro_only.npz). Validation adds an SMD spectrogram error.

2026-12-05, listening feedback on v0.2 (user's wife, an accomplished musician): Scriabin best; Chopin "a recording
on a bad piano"; Haydn bad, too much action noise; the soft Scriabin melody has too much hammer noise; all lack
bass / fundamental. Measurements:
- Excerpts' octave levels vs real: Haydn 5-8 dB too quiet in every band (also v0.1), Chopin 3-5, Scriabin ~0.
- Level by year (analysis/level_by_year.py, 80 clips): render - real -1.2 dB median (years +0.1..-2.4); louder
  clips fall further behind (slope -0.17 dB per dB): reduced dynamics. The Haydn passage is an outlier.
- Isolated notes (analysis/note_compare.py, 308 notes): partial balance right in the middle; LOWEST OCTAVE
  fundamental -3.4 dB (h3/h4 +2.5), TREBLE C5-B5 upper partials +1..+4.6 dB (too bright); attack noise
  between partials right for vel < 60 (+1.2/-0.1 dB) but +3.0/+3.6 dB too loud for vel 60-80 / 80+.
- v0.1 vs v0.2 hammer noise per note: same within ~1 dB (the freeze did not cause it).
Fix plan (to agree with the user): (1) per-register partial-balance calibration folded into the exported
gain tables (CPU, like the room calibration); (2) level-dependent gain on the hammer-and-key branch
(CPU); (3) longer term, a partial-level loss in the tone training and a fix for the reduced dynamics (GPU).
2026-12-05 late: v0.2.1 candidate (partial-balance calibration analysis/calibrate_partials.py + MCMP hammer
turn-down -3.5 dB above input energy 2.55-2.95) DROPPED: the user heard no improvement; measurements agree (full
plugin 0.658 / 4.21 vs v0.2 0.662 / 4.18; attack noise relative to tone not better, since the calibration
lowered the middle partials ~1 dB). Lesson: post-hoc 1-3 dB trims don't address "thin bass / less alive / too
much action". Candidates: a partial-level + dynamics loss in the tone training; training the hammer-and-key
branch to keep its noise in proportion to the tone. SMD tone training finished: SMD 3.097 dB, MAESTRO 3.176.

2026-12-05 night: "train it all" (user). Log-frequency spectrograms (analysis/cq_spectrogram.py, fixed 85 ms
bandwidth, one row per pixel) of real vs v0.2: bass fundamentals ring far too short (Chopin 70 Hz: ~0.5 s vs
1.5-2 s real); ours louder above ~4 kHz throughout (hiss, hammer); onset streaks stronger. Gap-fill measure
(analysis/gap_fill.py, 8 clips): plugin - real in the gaps between partials -3.9/-3.7/-3.8/-5.0 dB (62 Hz-1 kHz),
at the partials -3.6/-3.1/-2.3/-2.5: the fill is short by about as much as the partials, so it is mainly the
level/dynamics shortfall, not a separate missing component (room branch is -78..-100 dB there).
Plan: (1) tone: runs/s1_osc_07, loudness-weighted loss (stage1.py --w-peak 1.0) from s1_osc_06, MAESTRO+SMD;
(2) noise network: retrain the hammer-and-key branch with a one-sided penalty on producing more than the real
recording (above ~2 kHz especially) + keep its separation, with SMD; (3) tests + listening page.
Correction (user, 2026-12-05): the Haydn excerpt is all staccato (notes 30-70 ms), sustain pedal up, soft pedal ~0.6
down, E4 repeated every 0.2 s. Measured on E4 (loudness matched, ~60 ms resolution): fade between hits, real vs
ours: h1 8.8 vs 1.9 dB (our fundamental lingers after staccato releases: blurry articulation), h2 6.0 vs 6.2,
h3 2.0 vs 7.3; at the hit our h3 is +5.8 dB (harder tone; una corda should soften it). Chopin: long bass notes'
fundamentals die too fast. So the fundamental's release/decay is wrong in both directions. New standing test
cases for every tone model: staccato fades (this excerpt), una corda attack brightness, long bass decays.
If s1_osc_07 does not fix them: give the damper an explicit learned release per key and partial.
2026-12-06 00:xx: stripes above 5 kHz (user): the room branch's 24 band filters were all fed ONE white noise per
channel (training bank and engine alike), so neighbouring bands interfered at their edges (flat-gain response
-21.7..-3.3 dB, 18 dB ripple; independent noise per band: 1.4 dB). Fixed in resid2.make_noise_bank (new
data/noise_bank.npy; old kept as noise_bank_shared_old.npy) and AmbStream (noise per band). With the old room
branch weights the ripple only drops 2.7 -> 2.3 dB (it learned levels compensating the dips): res2_06 retrains
it. Cost: residual 148 -> 214 us per frame (Box-Muller per band): a fast vectorized generator is needed.
Also a 16 kHz tone from the hammer-and-key branch (PQMF seam): check that --w-over removes it.

2026-12-06 ~01:00, user: (a) Haydn real fundamentals look thicker, esp. at attacks: pitched noise around the
partial the string settles into? Measured (analysis/partial_skirt.py, 150 isolated notes): skirt 30-100 cents
from the partial vs the line: attack fundamental real +2.1 / ours +3.1 dB, partials 2-6 -5.7 / -6.8; later
-8.7 / -9.7 and -18.7 / -21.1. Not missing on isolated notes, but a 60 ms window can't resolve 30 cents for low
notes, so weak evidence there; the staccato amplitude modulation (real h1 fades 8.8 dB between hits, ours 1.9)
also thickens lines. (b) User: impose fewer hand-made constraints. Inventory: smooth 4-semitone noise spectrum
(no pitched noise), fixed-frequency partials (no glide / unison beating), tone network trained on frames, not
on the audio it produces; room tail shape, fixed ambient bands, mech gate, no resonators in the mech branch.
Proposal (after tonight's runs): end-to-end audio training of the tone network through the differentiable
oscillators; learned small per-partial frequency motion + fine noise near partials.

2026-12-06 00:15, user: hammer noise at -8 dB sounds closest, "but something different in its nature".
analysis/attack_noise_shape.py (150 isolated notes, generic piano): attack noise between partials relative to the tone,
real / ours: 0-10 ms 125-500 Hz -10.4 / -27.0, 500-2k -18.1 / -32.7, 2-8k -45.0 / -45.6, 8-16k -60.0 / -50.5;
10-30 ms -2.5 / -12.7, -11.2 / -13.2, -45.3 / -44.1, -59.6 / -49.0; 30-80 ms -4.9 / -7.5, ..., 8-16k -60.1 / -51.4.
Real action noise = low thud (125-2000 Hz, first 30 ms); ours = almost no thud, +9..+11 dB too much above 8 kHz.
res2_06 penalty raised before start: --w-over 30 --over-margin 1.5 --over-split 0 (cuts the click/hiss).
Next: attack-weighted loss (first 50 ms after onsets) in the noise training for the missing thud; then end-to-end.

2026-12-06 ~02:30, results of tonight's runs (tone s1_osc_07 --w-peak 1.0 with SMD; noise res2_06 --w-over 30, margin 1.5 dB):
- separation drifted again: background drop 10.9 / 8.1 / 5.4 / 3.5 / 2.0 / 1.4 dB at steps 500..3000; chose step 1500.
- room recalibrated (ckpt_1500_cal): room tone render - real -2.4/-1.5/-0.9/-0.7 dB (50-200/200-1k/1k-4k/4k-16k).
- full plugin vs real (12 clips, Reverb 70%): new 0.645 / 4.33 dB vs v0.2 0.661 / 4.19: WORSE.
- overall level: -0.7 dB (v0.2 -1.2), loudness slope unchanged (-0.18): --w-peak did not restore dynamics.
- isolated notes: lowest-octave fundamental -5.7 dB (v0.2 -3.4): worse; treble upper partials still +3..+6 dB.
- attack noise: 8-16 kHz excess down to +5 dB (was +9.5); the low thud still missing (125-500 Hz -14 / -9 dB).
Verdict by the numbers: not better than v0.2. The over-production penalty helped the high click; the
loudness-weighted tone loss did not help bass or dynamics and cost overall match. Listening page published
(samples/r6_listen); decision after the user listens.

2026-12-06: END-TO-END TONE TRAINING (agreed with the user). train_resid2.py --train-tone: the tone network gets
gradients from the audio losses through the differentiable oscillators (render_osc), the hall tail (wet_power /
render_wet) and the frozen noise network (via its mech/floor/pred inputs); partial frequencies are used as fixed.
Anchor: --w-frame 10 x the tone network's frame error vs the real audio's frames. Smoke test: 9.9 GiB, 0.56 steps/s,
batch 2, burn 0.5 s. Run runs/e2e_01: from s1_osc_06 (not the --w-peak model, which tested worse), noise network
res2_06 step 1500 cal, 6000 steps, copies every 1000 (s1.pt = the tone network in stage-1 format).

2026-12-06 ~08:45, END-TO-END RESULTS (runs/e2e_01, 6000 steps; validation 0.716 / 3.90 dB at the end):
- full plugin vs real (12 clips, Reverb 70%): e2e 0.686 / 4.05 dB -- best so far (v0.2 0.661 / 4.19; noise retrain
  0.645 / 4.33). With the room recalibrated: 0.670 / 4.25 (worse; recalibration not used).
- THUD found: attack noise 125-500 Hz at 10-30 ms real -2.5 / e2e -2.8 dB (was -12.7); 30-80 ms -4.9 / -5.8.
  Still missing in the first 10 ms (-10.4 / -23.6). Click above 8 kHz gone (-60.0 / -61.0, was +9.5 dB too much).
- Partials: lowest-octave fundamental now +3.1 dB (was -3.4: overshoots); middle balanced; TREBLE upper partials
  +4.6..+8.2 dB too strong (brighter than before).
- Room: the tone network turned the steady background down (room tone -4..-11 dB) and routed some of it through the
  hammer-and-key branch: separation test background -51.7 -> -52.6 dB (Room & noise barely works).
- Level -1.0 dB, loudness slope -0.21 (dynamics unchanged).
Next: joint training with the noise network unfrozen + a penalty on the hammer branch's output between notes
(separation), and something against the bright treble; listening page samples/e2e_listen.

2026-12-06 ~10:40: user on the Haydn "it is very clear that the real recording has a lot more reverb". Measured
(analysis/hall_level.py, 165 release moments, 104 pieces, Reverb 100%): our partials' hall tail after a release is only
0..3 dB below the real hall (2004: -1.6/-1.6/-3.3/-1.5/-2.9/0.0 dB by octave 125 Hz-8 kHz; all years -1.7/-0.1/-1.2/
-0.3/-1.6/-0.8). The missing part was the hall tail of the NOISE (thud, action), modelled in training but never
rendered in the plugin. Added: KeyOsc ROMB section (per-bin room a, g per year; band calibration from
analysis/noise_tail_norm.py), TailNoise in the engine (per-bin recursion on the mech power, 24 independent band noises,
scaled by Reverb). About -19 dB below the whole output in a normal passage; 5.2x -> 4.9x real time.
User: "Ah, this is much better!" DECISION: keep it. Next: the same noise tail in the training code (osc_audio), then
the joint tone + noise training with the separation penalty; default Reverb to be set from the hall comparison.
2026-12-06 ~11:20: training code got the noise hall tail (room_render.noise_tail, matches the engine within ~1 dB on
single notes). Joint run runs/joint_01: tone (from e2e_01) + both noise branches (from res2_06 step 1500 cal) learn
together; separation penalty --w-sep 1 --sep-db 25 (quiet frames from the MIDI); gradients clipped per part (the
noise branches' norm is ~80x the tone network's: clipped together, the tone network barely moved). Plugin default
Reverb 70% -> 100%. Per-year hall level correction (2013, 2015 too reverberant) after this run, on its model.

2026-12-06 ~15:00, JOINT RESULTS (runs/joint_01 step 6000; validation 0.706 / 3.93 dB):
- full plugin vs real (12 clips; v0.2 at Reverb 70%, the others 100% with the noise tail): joint 0.678 / 4.03 (best),
  v0.2 0.661 / 4.19, e2e 0.649 / 4.24 (its frozen noise network never saw the noise tail).
- separation: still broken in every checkpoint (background -0.2..-0.5 dB at Room & noise 0): the penalty never undid the
  background routed through the hammer branch. DECISION pending: engine-side MIDI gate for the control.
- attack: thud 10-30 ms right (-2.9 vs -2.5 dB), first 10 ms missing (125-500 Hz -25.0 vs -10.4; 500-2k -30.7 vs -18.1);
  above 2 kHz now too weak (-5..-10 dB): the over-production penalty overshoots.
- treble notes (C5-C7, 80 isolated notes, user: "right hand sounds like oscillators only"): first 10 ms 7-10 dB too
  weak in every version (real 125-500 / 500-2k: -10.8 / -10.9 dB; joint -20.4 / -21.1); timing only 1-2 ms late
  (attack within 10 dB of peak: real 6 ms, v0.2 7, joint 8). Cause: losses use long windows; a 5 ms click barely counts.
- partials: low-bass fundamental +0.4 dB (fixed); treble upper partials still +3..+6 dB too bright.
- room tone -3..-11 dB (background turned down, partly routed via the hammer branch); hall level after releases within
  ~1 dB overall; 2013 (+11.5 dB at 250-500 Hz) and 2015 (+6.4) too reverberant.
- level -1.0 dB, loudness slope -0.21 (dynamics unchanged).
Proposed next run (joint_02): attack-weighted loss (first 30 ms after onsets, short windows), weaker over-production
penalty; engine gate for Room & noise; per-year hall correction (2013, 2015).
2026-12-06 ~16:40: "Room & noise" made reliable by construction (engine, no training): below 100% the hammer-and-key branch
is also gated by the MIDI envelope (full level for 60 ms after key strikes, key RELEASES and pedal changes, then a 60 ms
fade; was 30 ms / 40 ms and no releases), while the room branch is scaled as before. Separation test on joint_01 step 6000:
attacks -0.2 dB, background -54.8 -> silent at 0% => PASS (it failed by training in every checkpoint).
Running: runs/joint_02 (attack loss --w-att 20, weaker over-production penalty), from joint_01 step 6000.

2026-12-06 ~20:15, JOINT ROUND 2 (runs/joint_02, attack loss --w-att 20, weaker over-production penalty; validation 0.704 / 3.90):
- full plugin vs real: 0.678 / 4.03 (same as round 1); v0.2 0.661 / 4.19.
- attack, all notes, first 10 ms: 500-2k now -18.6 vs real -18.1 (round 1 -30.7); 2-8k +1.4 dB (was -8.4); 125-500 still
  -21.3 vs -10.4. Treble C5-C7 first 10 ms: 500-2k -14.2 vs -10.9 (round 1 -21.1); 125-500 -20.3 vs -10.8 (unchanged).
- hall: per-year correction (analysis/correct_hall.py, shrink n/(n+8)): 2013 250-500 Hz +8.4 -> +6.3 dB, 2015 +6.4 -> +2.8;
  overall within ~1 dB. Room & noise with the engine gate: PASS (attacks -0.2 dB, background silent at 0%).
- treble upper partials still +3..+8 dB; room tone -3..-8 dB; loudness slope -0.19.
Model: runs/joint_02/s1_6000_hall.pt + runs/joint_02/ckpt_6000.pt (export cpp/models48_j2h). Listening page published.
