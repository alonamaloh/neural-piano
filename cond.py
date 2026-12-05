"""Conditioning from a log-mel spectrogram of the real audio (vocoder test).

Frames are 10 ms apart (hop 160 at 16 kHz) with a 64 ms window centered on the
frame. Each sample gets the spectrogram linearly interpolated to its time, so
the model sees up to 32 ms of the future. That is fine for this test: a
MIDI-to-spectrogram model would hand frames to the vocoder ahead of time.
"""

import torch
import torch.nn.functional as F
import torchaudio

N_MELS = 80
HOP = 160


class MelCond(torch.nn.Module):
    def __init__(self, sr=16000, n_fft=1024, hop=HOP, n_mels=N_MELS):
        super().__init__()
        self.hop = hop
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels,
            f_min=20.0, f_max=sr / 2, power=2.0, center=True)

    @torch.no_grad()
    def forward(self, audio):
        """audio [B, T] float in [-1, 1) -> per-sample features [B, T, n_mels]."""
        with torch.autocast("cuda", enabled=False):
            m = self.mel(audio.float())                       # [B, n_mels, T // hop + 1]
            m = (torch.log(m + 1e-5) + 5.0) / 5.0             # roughly in [-1.3, 1.5]
            n = audio.shape[-1]
            pos = torch.arange(n, device=audio.device) / self.hop
            i0 = pos.floor().long().clamp(max=m.shape[-1] - 2)
            w = (pos - i0)[None, None]
            m = m[..., i0] * (1 - w) + m[..., i0 + 1] * w     # [B, n_mels, T]
            return m.transpose(1, 2).contiguous()
