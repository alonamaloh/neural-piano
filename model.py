"""Sample-level autoregressive piano model built from complex gated recurrences.

Each block has a "horizontal" part (a recurrence over time, one gate per channel)
and a "vertical" part (a SwiGLU MLP at each time step), both with residuals:

    u      = RMSNorm(x[t])
    z, v   = Linear(u)                      # z: N reals, v: N complex
    g[t]   = sigmoid(z) * exp(i * theta)    # complex gate, elementwise
    h[t]   = g[t] ⊙ h[t-1] + (1 - |g[t]|) ⊙ v
    x[t]  += W_h · [Re h[t-1], Im h[t-1]]   # exclusive: uses the state before t
    x[t]  += SwiGLU(RMSNorm(x[t]))

theta is a learned angle per channel, so each channel is a damped resonator
whose damping is controlled by the input. The factor (1 - |g|) guarantees
|h| <= max |v|, however long the memory.

The recurrence is linear in h, so training computes it with a chunked parallel
scan (in float32). Inference runs one sample at a time with `step`.

Network input at step t: the previous audio sample x[t-1] (raw and mu-law) and
the MIDI features describing time t (see midi_features.py). Output: parameters
of a mixture of discretized logistics for audio sample x[t].
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from midi_features import N_FEATURES


# ----------------------------------------------------------------------------
# Parallel scan for h[t] = a[t] * h[t-1] + b[t]  (complex, elementwise)
# ----------------------------------------------------------------------------

def linear_scan_torch(log_a, b, h0, chunk=64):
    """Inclusive scan. log_a, b: complex [B, T, N]; h0: complex [B, N].

    Returns h: complex [B, T, N] with h[:, t] the state after step t.
    Works in chunks: a short sequential loop inside every chunk (all chunks at
    once), then a recursive scan over the chunk end states.
    """
    B, T, N = b.shape
    if T <= chunk:
        a = torch.exp(log_a)
        h, out = h0, []
        for t in range(T):
            h = a[:, t] * h + b[:, t]
            out.append(h)
        return torch.stack(out, dim=1)

    n = -(-T // chunk)
    pad = n * chunk - T
    if pad:
        log_a = F.pad(log_a, (0, 0, 0, pad))  # log a = 0 -> a = 1
        b = F.pad(b, (0, 0, 0, pad))
    la = log_a.view(B, n, chunk, N)
    bb = b.view(B, n, chunk, N)
    a = torch.exp(la)

    # Scan inside every chunk, starting from zero.
    h = torch.zeros(B, n, N, dtype=b.dtype, device=b.device)
    hs = []
    for i in range(chunk):
        h = a[:, :, i] * h + bb[:, :, i]
        hs.append(h)
    hs = torch.stack(hs, dim=2)                     # [B, n, chunk, N]
    log_acum = torch.cumsum(la, dim=2)              # log of product of a's

    # State entering each chunk.
    H = linear_scan_torch(log_acum[:, :, -1], hs[:, :, -1], h0, chunk)   # [B, n, N]
    H_prev = torch.cat([h0[:, None], H[:, :-1]], dim=1)

    h = hs + torch.exp(log_acum) * H_prev[:, :, None]
    return h.reshape(B, n * chunk, N)[:, :T]


def linear_scan(log_a, b, h0):
    """Fused Triton kernel for complex64 on CUDA (scan_triton.py); the chunked
    PyTorch version otherwise (CPU, float64 tests)."""
    if b.is_cuda and b.dtype == torch.complex64:
        from scan_triton import linear_scan as triton_scan
        return triton_scan(log_a, b, h0)
    return linear_scan_torch(log_a, b, h0)


# ----------------------------------------------------------------------------
# Block
# ----------------------------------------------------------------------------

def key_frequencies():
    """Equal-tempered pitch of the 88 piano keys, A0..C8, in Hz."""
    return 440.0 * 2.0 ** ((torch.arange(88) + 21 - 69) / 12)


def _log_uniform(n, lo, hi):
    return torch.exp(torch.empty(n).uniform_(math.log(lo), math.log(hi)))


class ComplexGatedBlock(nn.Module):
    """One horizontal (complex gated scan) + vertical (SwiGLU) block.

    Channel layout (N channels):
      - resonators_per_key * 88 resonators, tuned to the piano keys. With R
        resonators per key, the decay-time range is split into R log bands, so
        copy r of every key starts in band r (e.g. R=2: one fast, one slow).
      - the remaining channels are faders: they never ring (theta = 0 fixed).
    Pitch is learned on a log scale, theta = theta_key * exp(log_pitch), so a
    step of the optimizer moves every key by the same musical interval (train
    log_pitch with a small learning rate). Decay times are learned through the
    gate logits.
    """

    def __init__(self, C, N, H, sr, resonators_per_key=1,
                 resonator_tau=(0.1, 10.0), fader_tau=(1e-3, 10.0)):
        super().__init__()
        n_res = 88 * resonators_per_key
        assert n_res <= N, f"need N >= {n_res} for {resonators_per_key} resonators per key"
        self.N = N
        self.norm1 = nn.RMSNorm(C)
        self.in_proj = nn.Linear(C, 3 * N)          # gate logits, v real, v imag
        self.out_proj = nn.Linear(2 * N, C)
        self.norm2 = nn.RMSNorm(C)
        self.mlp_in = nn.Linear(C, 2 * H)
        self.mlp_out = nn.Linear(H, C)

        with torch.no_grad():
            theta_base = torch.zeros(N)
            tau = torch.empty(N)
            lo, hi = math.log(resonator_tau[0]), math.log(resonator_tau[1])
            for r in range(resonators_per_key):
                band = (math.exp(lo + (hi - lo) * r / resonators_per_key),
                        math.exp(lo + (hi - lo) * (r + 1) / resonators_per_key))
                ch = slice(88 * r, 88 * (r + 1))
                theta_base[ch] = 2 * math.pi * key_frequencies() / sr
                tau[ch] = _log_uniform(88, *band)
            tau[n_res:] = _log_uniform(N - n_res, *fader_tau)
            self.register_buffer("theta_base", theta_base)
            self.log_pitch = nn.Parameter(torch.zeros(N))

            mag = torch.exp(-1.0 / (tau * sr))
            self.in_proj.bias[:N] = torch.log(mag) - torch.log1p(-mag)  # logit of |g|
            self.in_proj.weight[:N] *= 0.1          # gates start close to the bias

            # Fresh blocks start as the identity.
            nn.init.zeros_(self.out_proj.weight); nn.init.zeros_(self.out_proj.bias)
            nn.init.zeros_(self.mlp_out.weight); nn.init.zeros_(self.mlp_out.bias)

    @property
    def theta(self):
        return self.theta_base * torch.exp(self.log_pitch)

    def _gate_and_value(self, x):
        # The recurrence always runs in at least float32 (never bf16).
        dt = torch.promote_types(self.theta_base.dtype, torch.float32)
        z, vr, vi = self.in_proj(self.norm1(x)).to(dt).split(self.N, dim=-1)
        log_a = torch.complex(F.logsigmoid(z), self.theta.to(dt).expand_as(z))
        keep_out = torch.sigmoid(-z)                # 1 - |g|, accurate near |g| = 1
        b = torch.complex(vr * keep_out, vi * keep_out)
        return log_a, b

    def _vertical(self, x, h_prev):
        x = x + self.out_proj(torch.cat([h_prev.real, h_prev.imag], dim=-1).to(x.dtype))
        a, g = self.mlp_in(self.norm2(x)).chunk(2, dim=-1)
        return x + self.mlp_out(F.silu(a) * g)

    def forward(self, x, h0, keep=None):
        """x: [B, T, C]; h0: complex [B, N]. Returns new x and final state.
        keep: optional [B, T] (1/0): where 0, the state is reset to zero after
        that step (used by KeyNet for silent keys)."""
        log_a, b = self._gate_and_value(x)
        if keep is not None:
            k = keep[..., None].to(log_a.real.dtype)
            log_a = log_a - 80.0 * (1 - k)      # |a| -> e^-80: nothing is carried over
            b = b * k
        with torch.autocast(device_type=x.device.type, enabled=False):
            h = linear_scan(log_a, b, h0)
        h_prev = torch.cat([h0[:, None], h[:, :-1]], dim=1)
        return self._vertical(x, h_prev), h[:, -1]

    def step(self, x, h):
        """One time step. x: [B, C]; h: complex [B, N] (state before this step)."""
        log_a, b = self._gate_and_value(x)
        return self._vertical(x, h), torch.exp(log_a) * h + b


# ----------------------------------------------------------------------------
# Output heads over 16-bit audio. Both give exact log-likelihoods of the 16-bit
# sample, so their losses are directly comparable.
# ----------------------------------------------------------------------------

def to_int16_index(x):
    """Audio in [-1, 1) (multiples of 1/32768) -> integer 0 .. 65535."""
    return (torch.round(x * 32768).long() + 32768).clamp(0, 65535)


def from_int16_index(u):
    return (u.float() - 32768) / 32768


class DualSoftmaxHead(nn.Module):
    """WaveRNN-style: p(u) = p(coarse) * p(fine | coarse), where coarse is the
    top 8 bits of the 16-bit sample and fine the bottom 8 bits."""

    def __init__(self, C, H=128):
        super().__init__()
        self.coarse = nn.Linear(C, 256)
        self.fine_in = nn.Linear(C, H)
        self.coarse_emb = nn.Embedding(256, H)
        self.fine_out = nn.Linear(H, 256)

    def coarse_logits(self, h):
        return self.coarse(h).float()

    def fine_logits(self, h, c):
        return self.fine_out(F.silu(self.fine_in(h) + self.coarse_emb(c).to(h.dtype))).float()

    def nll(self, h, target):
        u = to_int16_index(target)
        c, f = u >> 8, u & 255
        lc, lf = self.coarse_logits(h), self.fine_logits(h, c)
        return (F.cross_entropy(lc.flatten(0, -2), c.flatten(), reduction="none")
                + F.cross_entropy(lf.flatten(0, -2), f.flatten(), reduction="none")).view(c.shape)

    def coarse_sq_err(self, h, target):
        """Expected squared distance, in coarse steps (1/128 of full scale), between
        the coarse byte drawn from the prediction and the true one."""
        c = to_int16_index(target) >> 8
        p = torch.softmax(self.coarse_logits(h), dim=-1)
        k = torch.arange(256, device=h.device, dtype=p.dtype)
        return (p * (k - c[..., None].to(p.dtype)) ** 2).sum(-1)

    def sample(self, h, temperature=1.0):
        c = torch.distributions.Categorical(logits=self.coarse_logits(h) / temperature).sample()
        f = torch.distributions.Categorical(logits=self.fine_logits(h, c) / temperature).sample()
        return from_int16_index(c * 256 + f)


class MixtureHead(nn.Module):
    """Mixture of K discretized logistics."""

    def __init__(self, C, K=10):
        super().__init__()
        self.proj = nn.Linear(C, 3 * K)

    def nll(self, h, target):
        return mol_nll(self.proj(h).float(), target)

    def sample(self, h, temperature=1.0):
        return mol_sample(self.proj(h).float(), temperature)


# ----------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------

def mu_law(x, mu=255.0):
    return torch.sign(x) * torch.log1p(mu * x.abs()) / math.log1p(mu)


class PianoNet(nn.Module):
    """forward/step return the final hidden vector; net.head turns it into a
    distribution over the next sample (net.head.nll, net.head.sample)."""

    def __init__(self, C=128, N=128, H=384, n_blocks=6, K=10, sr=16000,
                 resonators_per_key=1, head="dual", checkpoint=False, n_cond=N_FEATURES):
        super().__init__()
        self.checkpoint = checkpoint  # recompute blocks in backward to save memory
        self.N = N
        self.stem = nn.Linear(2 + n_cond, C)  # conditioning: MIDI features or mel
        self.blocks = nn.ModuleList(ComplexGatedBlock(C, N, H, sr, resonators_per_key)
                                    for _ in range(n_blocks))
        self.norm_out = nn.RMSNorm(C)
        self.head = DualSoftmaxHead(C) if head == "dual" else MixtureHead(C, K)

    def state_dtype(self):
        return torch.promote_types(self.blocks[0].theta_base.dtype, torch.float32).to_complex()

    def initial_state(self, batch, device):
        return [torch.zeros(batch, self.N, dtype=self.state_dtype(), device=device)
                for _ in self.blocks]

    def _embed(self, prev_audio, midi):
        return self.stem(torch.cat([prev_audio[..., None], mu_law(prev_audio)[..., None],
                                    midi], dim=-1))

    def forward(self, prev_audio, midi, states=None):
        """prev_audio: [B, T] (x[t-1]); midi: [B, T, 355] (state at t).
        Returns the hidden vector [B, T, C] for predicting x[t], and final states."""
        if states is None:
            states = self.initial_state(prev_audio.shape[0], prev_audio.device)
        x = self._embed(prev_audio, midi)
        new_states = []
        for block, h0 in zip(self.blocks, states):
            if self.checkpoint and torch.is_grad_enabled():
                x, h = torch.utils.checkpoint.checkpoint(block, x, h0, use_reentrant=False)
            else:
                x, h = block(x, h0)
            new_states.append(h)
        return self.norm_out(x), new_states

    @torch.no_grad()
    def step(self, prev_sample, midi, states):
        """prev_sample: [B]; midi: [B, 355]. Returns hidden [B, C] and states."""
        x = self._embed(prev_sample, midi)
        new_states = []
        for block, h in zip(self.blocks, states):
            x, h = block.step(x, h)
            new_states.append(h)
        return self.norm_out(x), new_states


# ----------------------------------------------------------------------------
# Mixture of discretized logistics over 16-bit audio in [-1, 1)
# ----------------------------------------------------------------------------

HALF_BIN = 0.5 / 32768
LOG_SCALE_MIN = -12.0


def _split(params):
    logits, mu, log_s = params.chunk(3, dim=-1)
    return logits, torch.tanh(mu), log_s.clamp(min=LOG_SCALE_MIN)


def mol_nll(params, target):
    """Negative log-likelihood (nats) of target [..] under params [.., 3K]."""
    logits, mu, log_s = _split(params)
    x = target[..., None]
    centered = x - mu
    inv_s = torch.exp(-log_s)
    plus = inv_s * (centered + HALF_BIN)
    minus = inv_s * (centered - HALF_BIN)
    log_cdf_plus = -F.softplus(-plus)               # log sigmoid(plus), lowest bin
    log_1m_cdf_minus = -F.softplus(minus)           # log (1 - sigmoid(minus)), top bin
    cdf_delta = torch.sigmoid(plus) - torch.sigmoid(minus)
    mid = inv_s * centered
    log_pdf_mid = mid - log_s - 2 * F.softplus(mid) + math.log(2 * HALF_BIN)
    log_p = torch.where(
        x < -0.9999, log_cdf_plus,
        torch.where(x > 0.9999, log_1m_cdf_minus,
                    torch.where(cdf_delta > 1e-5, torch.log(cdf_delta.clamp(min=1e-12)),
                                log_pdf_mid)))
    return -torch.logsumexp(log_p + F.log_softmax(logits, dim=-1), dim=-1)


def mol_sample(params, temperature=1.0):
    logits, mu, log_s = _split(params)
    k = torch.distributions.Categorical(logits=logits).sample()
    mu = mu.gather(-1, k[..., None])[..., 0]
    s = torch.exp(log_s.gather(-1, k[..., None])[..., 0]) * temperature
    u = torch.rand_like(mu).clamp(1e-5, 1 - 1e-5)
    x = mu + s * (torch.log(u) - torch.log1p(-u))
    return (torch.round(x.clamp(-1, 1 - 1 / 32768) * 32768) / 32768)
