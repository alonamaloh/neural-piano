**New in v0.3:**
- Both networks were retrained together on the final audio, against the real recordings: stronger
  bass fundamentals, the hammer "thud" and click at the start of each note, faster damping when keys are released.
- The hall's echo now includes the noise (thud, action), not only the strings: much more like the
  real halls. Reverb is 100% by default and measured within about 2 dB of the real halls.
- "Room & noise" now removes the steady background reliably while keeping each note's key noise.
- New Recording choice: **SMD studio** (Saarland Music Data, a closer-miked studio piano). The
  MAESTRO choices are now named "MAESTRO 2004" … "MAESTRO 2018".
- Fixed: stripes in the high-frequency hiss.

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
