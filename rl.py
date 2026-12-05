"""RL fine-tuning: reward free-running audio for matching the target spectrogram.

The policy is the vocoder itself; an action is one sampled 16-bit sample
(coarse then fine byte). An episode starts from a real stretch of a recording:
the state is teacher-forced through `prime` seconds of real audio, then the
model runs on its own samples for `len` seconds. Several episodes (a group)
share each starting point.

Rollouts run in the C++ engine (cpp/libpiano.so), on CPU threads, in a
background Python thread (ctypes releases the GIL), so they overlap with
normal training steps on the GPU. They use a snapshot of the weights taken
when they were submitted: a few optimizer steps stale, which we ignore
(plain REINFORCE; `lp_gap` in the log shows how far the GPU's log-probs are
from the ones the rollouts were drawn with).

Reward: for every 5 ms frame, minus the mean over the filter-bank bins of
|dB difference| between generated and real audio (capped at CAP_DB).
Advantage of a frame: its reward minus the mean reward of the *other*
episodes of the group at that frame (leave-one-out baseline), summed forward
in time with discount gamma per frame. Every sample in a frame gets that
frame's advantage. Loss: -mean(advantage * log p(sample)), computed in one
parallel forward pass over the generated audio.
"""

import concurrent.futures
import copy
import ctypes
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import collate
from export_cpp import export_state
from logbank import HOP, PRE_ROLL, spec_features
from model import to_int16_index

CAP_DB = 40.0
LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpp", "libpiano.so")


class Engine:
    """ctypes wrapper of the C++ rollout API."""

    def __init__(self, lib=LIB):
        self.lib = ctypes.CDLL(lib)
        self.lib.pn_load.restype = ctypes.c_void_p
        self.lib.pn_load.argtypes = [ctypes.c_char_p]
        self.lib.pn_free.argtypes = [ctypes.c_void_p]
        P = ctypes.POINTER
        self.lib.pn_rollouts.restype = ctypes.c_int
        self.lib.pn_rollouts.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            P(ctypes.c_float), ctypes.c_int, P(ctypes.c_float), ctypes.c_int, ctypes.c_float,
            ctypes.c_uint64, ctypes.c_int, P(ctypes.c_int32), P(ctypes.c_float)]
        self.model = None

    def load(self, path):
        if self.model:
            self.lib.pn_free(self.model)
        self.model = self.lib.pn_load(path.encode())
        if not self.model:
            raise RuntimeError(f"could not load {path}")

    def rollouts(self, frames, prime, group, n_gen, hop, temperature=1.0, seed=0, threads=16):
        frames = np.ascontiguousarray(frames, np.float32)       # [S, F, n_cond]
        prime = np.ascontiguousarray(prime, np.float32)         # [S, n_prime + 1]
        S, F, _ = frames.shape
        u = np.empty((S, group, n_gen), np.int32)
        lp = np.empty((S, group, n_gen), np.float32)
        fp = ctypes.POINTER(ctypes.c_float)
        rc = self.lib.pn_rollouts(self.model, S, group, hop, F, frames.ctypes.data_as(fp),
                                  prime.shape[1] - 1, prime.ctypes.data_as(fp), n_gen, temperature,
                                  seed, threads, u.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                                  lp.ctypes.data_as(fp))
        if rc:
            raise RuntimeError(f"pn_rollouts failed ({rc})")
        return u, lp


class RLTrainer:
    def __init__(self, corpus, bank, config, dev, starts=4, group=8, prime=1.0, length=0.5,
                 gamma=0.9, threads=16, workdir="/dev/shm", seed=0, adv="both", net=None, kl=0.0, ref=None):
        sr = config["sr"]
        self.corpus, self.bank, self.config, self.dev = corpus, bank, config, dev
        self.S, self.G, self.gamma, self.threads = starts, group, gamma, threads
        # "both": plain REINFORCE. "positive": only better-than-the-group frames
        # count (self-imitation); pushing sampled values *down* spreads their
        # probability over all 255 others and makes the output noisier.
        assert adv in ("both", "positive")
        self.adv = adv
        # KL penalty toward a frozen copy of the starting model, on the rollout
        # audio: compares full distributions (all 256 coarse values, and the
        # fine byte given the drawn coarse one), so randomness cannot creep in
        # through the tails the way it does with single-sample pushes.
        # ref: a model to stay close to (e.g. the running average of the weights,
        # which follows normal training slowly); default: a frozen copy of the
        # starting model.
        self.kl = kl
        self.ref = None
        if kl:
            if ref is None:
                ref = copy.deepcopy(net).eval().requires_grad_(False)
                ref.checkpoint = False
            self.ref = ref
        self.n_prime = int(prime * sr) // HOP * HOP
        self.n_gen = int(length * sr) // HOP * HOP
        assert corpus.pre == PRE_ROLL, "corpus must deliver the filter-bank pre-roll"
        self.rng = random.Random(seed + 777)
        self.engine = Engine()
        self.path = os.path.join(workdir, f"piano_rl_{os.getpid()}.bin")
        self.pool = concurrent.futures.ThreadPoolExecutor(1)
        self.future = None
        self.n_submitted = 0

    # -- rollouts (background) ------------------------------------------------

    def busy(self):
        return self.future is not None

    def ready(self):
        return self.future is not None and self.future.done()

    def submit(self, net):
        """Snapshot the weights and start rollouts for a fresh set of clips."""
        sd = {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}
        n = self.n_prime + self.n_gen
        b = collate([self.corpus.random_clip(self.rng, n) for _ in range(self.S)])
        pre, prev, target = (b[k].to(self.dev) for k in ("pre", "prev", "target"))
        cond = spec_features(self.bank, pre, target)                     # [S, n, n_cond]
        job = dict(pre=pre, prev=prev, target=target, cond=cond,
                   frames=cond[:, ::HOP].float().cpu().numpy(),
                   prime=prev[:, :self.n_prime + 1].float().cpu().numpy())
        self.n_submitted += 1
        self.future = self.pool.submit(self._rollout, sd, job, self.n_submitted)

    def _rollout(self, sd, job, seed):
        t0 = time.time()
        export_state(sd, self.config, self.path)
        self.engine.load(self.path)
        u, lp = self.engine.rollouts(job["frames"], job["prime"], self.G, self.n_gen, HOP,
                                     seed=seed, threads=self.threads)
        return job, u, lp, time.time() - t0

    # -- loss (main thread, GPU) ----------------------------------------------

    @torch.no_grad()
    def _rewards(self, job, gen):
        """Per-frame reward [S*G, F] and the generated audio's dB error."""
        S, G, n_p = self.S, self.G, self.n_prime
        k0 = (PRE_ROLL + n_p) // HOP
        real = torch.cat([job["pre"], job["target"]], dim=1)
        R = self.bank.frames(real)[:, k0:]                                  # [S, F, bins]
        head = torch.cat([job["pre"], job["target"][:, :n_p]], dim=1).repeat_interleave(G, 0)
        Gs = self.bank.frames(torch.cat([head, gen], dim=1))[:, k0:]        # [S*G, F, bins]
        err = ((Gs - R.repeat_interleave(G, 0)).abs() * (10 / math.log(10))).clamp(max=CAP_DB)
        return -err.mean(-1)

    def loss(self, net):
        """Policy-gradient loss for the finished rollouts, plus stats."""
        job, u, lp_cpp, t_roll = self.future.result()
        self.future = None
        S, G, n_p, n_g = self.S, self.G, self.n_prime, self.n_gen
        gen = (torch.from_numpy(u).to(self.dev).float() - 32768) / 32768     # [S, G, n_g]
        gen = gen.view(S * G, n_g)

        r = self._rewards(job, gen)                                          # [S*G, F]
        rg = r.view(S, G, -1)
        base = (rg.sum(1, keepdim=True) - rg) / (G - 1)                      # leave-one-out
        a = (rg - base).view(S * G, -1)
        ret = torch.zeros_like(a)
        acc = torch.zeros_like(a[:, 0])
        for k in range(a.shape[1] - 1, -1, -1):
            acc = a[:, k] + self.gamma * acc
            ret[:, k] = acc
        ret = ret / (ret.std() + 1e-6)
        if self.adv == "positive":
            ret = ret.clamp(min=0)
        adv = ret.repeat_interleave(HOP, dim=1)[:, :n_g]                    # per sample

        # float32, not bf16: the rollouts were drawn in float32, and bf16 alone
        # moves log-probs by ~0.17 nats per sample.
        with torch.autocast("cuda", enabled=False):
            with torch.no_grad():
                _, states = net(job["prev"][:, :n_p], job["cond"][:, :n_p])
            states = [h.repeat_interleave(G, 0) for h in states]
            first = job["prev"][:, n_p:n_p + 1].repeat_interleave(G, 0)      # real x[n_p - 1]
            inp = torch.cat([first, gen[:, :-1]], dim=1)
            cond = job["cond"][:, n_p:n_p + n_g].repeat_interleave(G, 0)
            hidden, _ = net(inp, cond, states)
            u_idx = to_int16_index(gen)
            c, f = u_idx >> 8, u_idx & 255
            lsc = F.log_softmax(net.head.coarse_logits(hidden), -1)
            lsf = F.log_softmax(net.head.fine_logits(hidden, c), -1)
            logp = lsc.gather(-1, c[..., None])[..., 0] + lsf.gather(-1, f[..., None])[..., 0]
            kl = torch.zeros((), device=self.dev)
            if self.ref is not None:
                with torch.no_grad():
                    _, rs = self.ref(job["prev"][:, :n_p], job["cond"][:, :n_p])
                    rs = [h.repeat_interleave(G, 0) for h in rs]
                    hr, _ = self.ref(inp, cond, rs)
                    rsc = F.log_softmax(self.ref.head.coarse_logits(hr), -1)
                    rsf = F.log_softmax(self.ref.head.fine_logits(hr, c), -1)
                kl = ((lsc.exp() * (lsc - rsc)).sum(-1) + (lsf.exp() * (lsf - rsf)).sum(-1)).mean()
        loss = -(adv * logp).mean() + self.kl * kl
        lp_cpp = torch.from_numpy(lp_cpp).to(self.dev).view(S * G, n_g)
        stats = dict(db_err=-r.mean().item(), kl=kl.item(),
                     lp_gap=(logp.detach().float() - lp_cpp).abs().mean().item(),
                     nll_own=-logp.detach().float().mean().item() / math.log(2),
                     t_roll=t_roll)
        return loss, stats
