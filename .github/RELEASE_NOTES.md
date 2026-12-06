**New in v0.2:** a **Reverb** control. The piano is now made dry, with the hall's echo as a separate,
learned part: 0% for a dry piano to use with your own reverb, 70% (default) closest to the original
recordings. The steady background ("Room & noise" at 100%) is now calibrated against the real recordings.

Download the zip for your computer, unzip it and follow its `INSTALL.txt`:

| file | for |
|---|---|
| `NeuralPiano-mac-arm64.zip` | Macs with Apple silicon (M1, M2, M3, M4…): AU, VST3 and a standalone app |
| `NeuralPiano-windows-x64.zip` | Windows 10/11, 64-bit: VST3 and a standalone app |
| `NeuralPiano-linux-x64.zip` | Linux, x86-64: VST3 and a standalone app |

**Mac:** the plugin isn't signed by a paid Apple developer account, so macOS blocks it. After
copying the plugins, run this once in Terminal:

    xattr -dr com.apple.quarantine ~/Library/Audio/Plug-Ins/VST3/"Neural Piano.vst3" ~/Library/Audio/Plug-Ins/Components/"Neural Piano.component"

Windows and Linux builds need a processor with AVX2 (almost any PC from 2015 on). Intel Macs:
build from source (see the README).

License: CC BY-NC-SA 4.0. Trained on MAESTRO v3.
