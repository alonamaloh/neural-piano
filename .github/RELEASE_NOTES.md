**Download `NeuralPiano-mac-arm64.zip`** (for Macs with Apple silicon: M1, M2, M3, M4…).

Unzip it and follow `INSTALL.txt`:

1. Copy `Neural Piano.component` to `~/Library/Audio/Plug-Ins/Components/` and
   `Neural Piano.vst3` to `~/Library/Audio/Plug-Ins/VST3/`.
2. The plugin isn't signed by a paid Apple developer account, so macOS blocks it. Run this once in
   Terminal:

       xattr -dr com.apple.quarantine ~/Library/Audio/Plug-Ins/VST3/"Neural Piano.vst3" ~/Library/Audio/Plug-Ins/Components/"Neural Piano.component"

3. Restart your music program. "Neural Piano" appears as an instrument.

Intel Macs, Windows and Linux: build from source; see the README.

License: CC BY-NC-SA 4.0. Trained on MAESTRO v3.
