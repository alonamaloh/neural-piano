# Neural Piano

A piano instrument plugin (AU / VST3 / standalone) whose sound is learned from real concert-grand
recordings. MIDI in, stereo audio out.

- **Tone:** one oscillator per string partial (88 keys × 32 partials). Their loudness, from
  attack to release, comes from a small neural network (KeyNetOsc), given the keys, the velocities
  and the pedal. Sympathetic ringing with the pedal down is included.
- **Everything else:** hammer and key noise, the attack "thump", air and hiss come from a second,
  small network (the noise network).
- **The hall:** a learned echo per recording, for the partials and the noise alike, with its own
  control (0% gives a dry piano for your own reverb).
- **Trained on** [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) (about 200 hours of
  Yamaha Disklavier concert recordings, with their exact MIDI) and the
  [Saarland Music Data](https://zenodo.org/records/13753319) (about 5 hours, a studio Disklavier).
  Both networks are trained together on the final audio, against the real recordings.
- **Runs in real time on a laptop CPU.** On an x86 desktop the engine runs about 4.8 times faster
  than real time.

## Download

| your computer | download | contains |
|---|---|---|
| Mac with Apple silicon (M1, M2, M3, M4…) | [NeuralPiano-mac-arm64.zip](https://github.com/alonamaloh/neural-piano/releases/latest/download/NeuralPiano-mac-arm64.zip) | AU, VST3, standalone app |
| Windows 10/11, 64-bit | [NeuralPiano-windows-x64.zip](https://github.com/alonamaloh/neural-piano/releases/latest/download/NeuralPiano-windows-x64.zip) | VST3, standalone app |
| Linux, x86-64 | [NeuralPiano-linux-x64.zip](https://github.com/alonamaloh/neural-piano/releases/latest/download/NeuralPiano-linux-x64.zip) | VST3, standalone app |

All versions and their notes: [Releases](https://github.com/alonamaloh/neural-piano/releases).
Windows and Linux need a processor with AVX2 (almost any PC from 2015 on). Intel Macs: build from
source (below).

## Install

Download the zip for your computer (above) and unzip it. Then:

**Mac**

1. In Finder, press Cmd+Shift+G and go to `~/Library/Audio/Plug-Ins/`. Copy:
   - `Neural Piano.component` into the `Components` folder (AU: Logic, GarageBand, REAPER),
   - `Neural Piano.vst3` into the `VST3` folder (VST3: REAPER, Ableton Live, Cubase, …).
2. macOS blocks plugins that aren't signed by a paid Apple developer account. Open Terminal
   (Applications > Utilities) and paste this line once:

       xattr -dr com.apple.quarantine ~/Library/Audio/Plug-Ins/VST3/"Neural Piano.vst3" ~/Library/Audio/Plug-Ins/Components/"Neural Piano.component"

3. Restart your music program (or make it rescan its plugins). "Neural Piano" appears as an
   instrument.

The zip also has `Neural Piano.app`, a standalone version you can play from a MIDI keyboard
without a music program. The first time, right-click it and choose Open.

**Windows**

1. Copy the `Neural Piano.vst3` folder into `C:\Program Files\Common Files\VST3\` (Windows asks for
   administrator permission; that's normal).
2. Restart your music program. "Neural Piano" appears as a VST3 instrument.

The standalone `Neural Piano.exe` runs without a music program. Windows may warn that the
publisher is unknown: click "More info", then "Run anyway".

**Linux**

1. `mkdir -p ~/.vst3 && cp -r "Neural Piano.vst3" ~/.vst3/`
2. Restart your music program. "Neural Piano" appears as a VST3 instrument.

The standalone app is `./Neural Piano`.

**Updating** from an earlier version: replace the old files with the new ones (same folders), and
on a Mac run the Terminal line again.

## Using it

Load "Neural Piano" as an instrument on a track and play, or drop one of the MIDI files from
`examples/midi/` on the track.

| control | what it does |
|---|---|
| **Recording** | which recording to imitate: **MAESTRO 2004** … **MAESTRO 2018** (concert halls; the piano, hall and microphones changed from year to year) or **SMD studio** (a closer-miked studio piano) |
| **Volume** | output level |
| **Room & noise** | 100%: the steady background of the recordings (hiss, air). 0%: removed. The piano and its key noise stay. |
| **Reverb** | the hall's echo: 0% is a dry piano (for your own reverb), 100% (default) is the learned hall, measured within about 2 dB of the real halls, up to 150% |

The plugin runs at 48 kHz inside and converts to your session's rate. It reports about 1 ms of
latency, which your DAW compensates for.

## Build from source

Needs a C++17 compiler, git and [CMake](https://cmake.org/download/). On a Mac, install Apple's
command-line tools first: `xcode-select --install`.

    git clone --recursive https://github.com/alonamaloh/neural-piano.git
    cd neural-piano/plugin
    cmake -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --config Release -j 8

The first step downloads [JUCE](https://juce.com), the plugin framework (about a minute). On a Mac,
add `-DCMAKE_OSX_ARCHITECTURES=arm64` (Apple silicon) or `=x86_64` (Intel) to the first `cmake`
line; on Windows, add `-A x64 -T ClangCL` (Visual Studio with its Clang tools). The build installs
the plugins into the usual folders by itself. On a Mac, `auval -v aumu Npn1 Nrpn` should then end
with `AU VALIDATION SUCCEEDED`.

### Speed test (no DAW needed)

From `plugin/`:

    c++ -std=c++17 -O3 -I../cpp -I../cpp/third_party/simde ../cpp/test_core.cpp -o np_bench
    ./np_bench models/ko.bin models/res.bin ../examples/midi/chopin_events.bin /tmp/out.wav 48000 --block 512 --seconds 30

On an Intel or AMD PC, add `-mavx2 -mfma -mf16c` after `-O3`. It prints how many times faster
than real time it runs. Below 1.0x means crackles.

Convert any MIDI file to the events format `np_bench` reads with `midi2events.py` (needs `mido`):

    python3 ../midi2events.py ../examples/midi/song.mid /tmp/song.events.bin

### Live playing without a DAW (Linux, ALSA)

`cpp/np_live.cpp` is a small headless realtime player: ALSA sequencer MIDI in → the same
`PluginCore` the plugin uses → ALSA PCM out. No GUI, no DAW; handy for a keyboard appliance
setup or a headless box. It auto-subscribes to readable MIDI ports (hot-plug included) and
takes the recording, reverb, room level, sample rate and buffer size as flags:

    make -C ../cpp np_live        # needs the ALSA headers (libasound2-dev on Debian/Ubuntu)
    ./../cpp/np_live models/ko.bin models/res.bin --year 10 --reverb 0 --room 0 --buffer 128

`--year` is an index into the recording list stored in `ko.bin` (for the current model:
0=MAESTRO 2004, 1=2006, 2=2008, 3=2009, 4=2011, 5=2013, 6=2014, 7=2015, 8=2017, 9=2018,
10=SMD studio). `--midi-name CASIO` restricts subscriptions to matching ports, `--test-note 60`
sounds one middle C at startup, Ctrl-C quits. Note the sequencer fd must be polled before
draining events — with PipeWire's ALSA seq plugin, `snd_seq_event_input_pending` alone
never reports queued events.

## How it was made

**[How Neural Piano works](docs/how_it_works.md)** explains the sound model, the networks, the training
and the real-time engine in detail.

The Python files train the networks with PyTorch on a GPU. The C++ engine in `cpp/` runs them in the
plugin, and `export_osc48.py` converts trained checkpoints into `plugin/models/*.bin`. The design
notes and the experiment log are in `design/`; `design/research_plan.md` is the current plan.
`data/tuning/` holds measurements from the recordings: tuning per key and recording, stereo phase per
partial, hall reverb times, and the calibration of the hall's echo of the noise.

Training needs the MAESTRO v3 audio (about 100 GB) and the Saarland Music Data (about 3 GB), which
are not included here.

## License

[Creative Commons Attribution-NonCommercial-ShareAlike 4.0](LICENSE) (CC BY-NC-SA 4.0). This
covers the code, the trained models (`plugin/models/`) and the measurements (`data/tuning/`).
In short: share and change it freely, but credit it, don't use it commercially, and release any
changes under the same license.

The trained models come from MAESTRO (same license) and the Saarland Music Data (see below). MAESTRO:
Curtis Hawthorne, Andriy Stasyuk, Adam Roberts, Ian Simon, Cheng-Zhi Anna Huang, Sander Dieleman,
Erich Elsen, Jesse Engel and Douglas Eck. "Enabling Factorized Piano Music Modeling and Generation
with the MAESTRO Dataset." ICLR 2019. The example MIDI files in `examples/midi/` are from MAESTRO.

The models are also trained on, and `data/tuning/smd_tables.npz` is measured from, the Saarland Music Data (SMD, version 2,
[Zenodo record 13753319](https://zenodo.org/records/13753319), CC BY-NC-SA 3.0, which allows
adaptations under a later version of the same license): Meinard Müller, Verena Konz, Wolfgang
Bogler and Vlora Arifi-Müller. "Saarland Music Data (SMD)." Late-Breaking and Demo Session of the
12th International Conference on Music Information Retrieval (ISMIR), 2011.

Used by the build, under their own licenses: [JUCE](https://juce.com) (downloaded at build time;
AGPLv3 or JUCE's own licenses) and [SIMDe](https://github.com/simd-everywhere/simde) (MIT).
