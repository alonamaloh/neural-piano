# Neural Piano

A piano instrument plugin (AU / VST3 / standalone) whose sound is learned from real concert-grand
recordings. MIDI in, stereo audio out.

- **Tone:** one oscillator per string partial (88 keys × 32 partials). Their loudness, from
  attack to release, comes from a small neural network (KeyNetOsc), given the keys, the velocities
  and the pedal. Sympathetic ringing with the pedal down is included.
- **Everything else:** hammer and key noise, the attack "thump", air and hiss come from a second,
  small network (the residual vocoder).
- **Trained on** [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro): about 200 hours
  of Yamaha Disklavier concert recordings, with their exact MIDI.
- **Runs in real time on a laptop CPU.** It uses about half of one core of an Apple M2 at 48 kHz.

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

Unzip the download. Each zip also has an `INSTALL.txt` with these steps.

**Mac**

1. Copy the plugins (in Finder, Cmd+Shift+G opens a folder by its path):
   - `Neural Piano.component` → `~/Library/Audio/Plug-Ins/Components/` (AU: Logic, GarageBand, REAPER)
   - `Neural Piano.vst3` → `~/Library/Audio/Plug-Ins/VST3/` (VST3: REAPER, Ableton Live, Cubase, …)
2. macOS blocks plugins that aren't signed by a paid Apple developer account. Open Terminal and
   run this once:

       xattr -dr com.apple.quarantine ~/Library/Audio/Plug-Ins/VST3/"Neural Piano.vst3" ~/Library/Audio/Plug-Ins/Components/"Neural Piano.component"

3. Restart your music program, or make it rescan its plugins.

**Windows:** copy the `Neural Piano.vst3` folder into `C:\Program Files\Common Files\VST3\` and
restart your music program. The standalone `Neural Piano.exe` runs without one; Windows may warn
about an unknown publisher: click "More info", then "Run anyway".

**Linux:** `mkdir -p ~/.vst3 && cp -r "Neural Piano.vst3" ~/.vst3/`, then restart your music
program. The standalone app is `./Neural Piano`.

## Using it

Load "Neural Piano" as an instrument on a track and play, or drop one of the MIDI files from
`examples/midi/` on the track.

| control | what it does |
|---|---|
| **Recording** | which MAESTRO year (2004–2018) to imitate: the piano, the hall and the microphones changed from year to year |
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

## How it was made

**[How Neural Piano works](docs/how_it_works.md)** explains the sound model, the networks, the training
and the real-time engine in detail.

The Python files train the networks with PyTorch on a GPU. The C++ engine in `cpp/` runs them in the
plugin, and `export_osc48.py` converts trained checkpoints into `plugin/models/*.bin`. The design
notes and the experiment log are in `design/`; `design/research_plan.md` is the current plan.
`data/tuning/` holds measurements from the recordings: tuning per key and year, stereo phase per
partial, and hall reverb times.

Training needs the MAESTRO v3 audio (about 100 GB), which is not included here.

## License

[Creative Commons Attribution-NonCommercial-ShareAlike 4.0](LICENSE) (CC BY-NC-SA 4.0). This
covers the code, the trained models (`plugin/models/`) and the measurements (`data/tuning/`).
In short: share and change it freely, but credit it, don't use it commercially, and release any
changes under the same license.

The trained models come from MAESTRO, which is under the same license:
Curtis Hawthorne, Andriy Stasyuk, Adam Roberts, Ian Simon, Cheng-Zhi Anna Huang, Sander Dieleman,
Erich Elsen, Jesse Engel and Douglas Eck. "Enabling Factorized Piano Music Modeling and Generation
with the MAESTRO Dataset." ICLR 2019. The example MIDI files in `examples/midi/` are from MAESTRO.

`data/tuning/smd_tables.npz` is measured from the Saarland Music Data (SMD, version 2,
[Zenodo record 13753319](https://zenodo.org/records/13753319), CC BY-NC-SA 3.0, which allows
adaptations under a later version of the same license): Meinard Müller, Verena Konz, Wolfgang
Bogler and Vlora Arifi-Müller. "Saarland Music Data (SMD)." Late-Breaking and Demo Session of the
12th International Conference on Music Information Retrieval (ISMIR), 2011.

Used by the build, under their own licenses: [JUCE](https://juce.com) (downloaded at build time;
AGPLv3 or JUCE's own licenses) and [SIMDe](https://github.com/simd-everywhere/simde) (MIT).
