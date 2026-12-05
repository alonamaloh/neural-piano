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

## Install on a Mac

You build the plugin from source. It takes about 10 minutes, most of it waiting.

1. Install Apple's command-line tools (compiler and git):

       xcode-select --install

2. Install CMake from <https://cmake.org/download/>, or with Homebrew: `brew install cmake`.
3. Get the code, including the SIMDe submodule:

       git clone --recursive https://github.com/alonamaloh/neural-piano.git
       cd neural-piano/plugin

4. Build:

       cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64
       cmake --build build --config Release -j 8

   The first step downloads [JUCE](https://juce.com), the plugin framework (about a minute).
   For an Intel Mac, use `-DCMAKE_OSX_ARCHITECTURES=x86_64`.

5. The build installs the plugins by itself:

   | file | format | for |
   |---|---|---|
   | `~/Library/Audio/Plug-Ins/Components/Neural Piano.component` | AU | Logic, GarageBand, REAPER |
   | `~/Library/Audio/Plug-Ins/VST3/Neural Piano.vst3` | VST3 | REAPER, Ableton Live, Cubase, … |

   There is also a standalone app in `plugin/build/NeuralPiano_artefacts/Release/Standalone/`.

6. Optional check of the AU version: `auval -v aumu Npn1 Nrpn` should end with
   `AU VALIDATION SUCCEEDED`.

### Sharing the built plugin with a friend

Send the two files from step 5. The friend copies them into the same two folders. macOS blocks
plugins that aren't signed by a paid Apple developer account. So the friend also runs this once in
Terminal:

    xattr -dr com.apple.quarantine ~/Library/Audio/Plug-Ins/VST3/"Neural Piano.vst3" ~/Library/Audio/Plug-Ins/Components/"Neural Piano.component"

## Linux and Windows

The same CMake steps build a VST3 and a standalone app on Linux; that is tested. On Intel and AMD
processors the plugin needs AVX2 (any PC from about 2015 on). Windows (Visual
Studio 2022) should work, but is not tested yet.

## Using it

Load "Neural Piano" as an instrument on a track and play, or drop one of the MIDI files from
`examples/midi/` on the track.

| control | what it does |
|---|---|
| **Recording** | which MAESTRO year (2004–2018) to imitate: the piano, the hall and the microphones changed from year to year |
| **Volume** | output level |
| **Room & noise** | 100%: the steady background of the recordings (hiss, air). 0%: removed. The piano and its key noise stay. |

The plugin runs at 48 kHz inside and converts to your session's rate. It reports about 1 ms of
latency, which your DAW compensates for.

### Speed test (no DAW needed)

From `plugin/`:

    c++ -std=c++17 -O3 -I../cpp -I../cpp/third_party/simde ../cpp/test_core.cpp -o np_bench
    ./np_bench models/ko.bin models/res.bin ../examples/midi/chopin_events.bin /tmp/out.wav 48000 --block 512 --seconds 30

On an Intel or AMD PC, add `-mavx2 -mfma -mf16c` after `-O3`. It prints how many times faster
than real time it runs. Below 1.0x means crackles.

## How it was made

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
