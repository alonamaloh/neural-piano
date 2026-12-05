"""48 kHz stereo training data (data/maestro48s), read from disk on demand.

The audio (129 GB) does not fit in RAM, so files are memory-mapped and clips
are read by a pool of threads ahead of the training loop. The disk is a
spinning one (about 20 ms per random clip), so batches are prefetched a few
steps ahead. Recently read files stay in the OS page cache.
"""

import csv
import os
import queue
import random
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch


class Corpus48:
    def __init__(self, root, split):
        self.root = root
        with open(os.path.join(root, "index.csv")) as f:
            self.rows = [r for r in csv.DictReader(f) if r["split"] == split]
        self.sr = int(self.rows[0]["sr"])
        self.lengths = np.array([int(r["n_samples"]) for r in self.rows])
        self._audio = {}

    def audio(self, i):
        """int16 [n, 2], memory-mapped."""
        if i not in self._audio:
            self._audio[i] = np.load(os.path.join(self.root, "audio", self.rows[i]["id"] + ".npy"),
                                     mmap_mode="r")
        return self._audio[i]

    def clip(self, i, start, n, pre=0):
        """float32 [2, pre + n]: samples start-pre .. start+n-1 (zeros before the file)."""
        a = self.audio(i)
        s0 = max(0, start - pre)
        seg = np.asarray(a[s0:start + n], dtype=np.float32).T / 32768
        if s0 > start - pre:
            seg = np.concatenate([np.zeros((2, s0 - (start - pre)), np.float32), seg], 1)
        return seg

    def random_pos(self, rng, n):
        ok = self.lengths > n + 1
        i = rng.choices(range(len(self.rows)), np.where(ok, self.lengths - n - 1, 0))[0]
        return i, rng.randrange(1, self.lengths[i] - n)


def batches(corpus, n, pre, B, seed, ahead=6, workers=8):
    """Endless stream of [B, 2, pre + n] float32 CUDA tensors, read ahead in threads."""
    q = queue.Queue(maxsize=ahead)

    def produce():
        rng = random.Random(seed)
        with ThreadPoolExecutor(workers) as ex:
            while True:
                pos = [corpus.random_pos(rng, n) for _ in range(B)]
                clips = list(ex.map(lambda p: corpus.clip(p[0], p[1], n, pre), pos))
                q.put(torch.from_numpy(np.stack(clips)).pin_memory())

    threading.Thread(target=produce, daemon=True).start()
    while True:
        yield q.get().cuda(non_blocking=True)
