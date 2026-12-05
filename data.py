"""Training data held entirely in RAM.

At startup, every audio file of a split is read once, front to back, into one
big int16 array, and every MIDI file is parsed (in parallel). Clips are then
cut from RAM at random. Features are built later on the GPU from each clip's
compact note list (see midi_features.features_torch).
"""

import csv
import os
import random
import time
from multiprocessing import Pool

import numpy as np
import torch

from midi_features import clip_events, collate_events, load_performance


def read_index(root, split):
    with open(os.path.join(root, "index.csv")) as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


class Corpus:
    """All audio and parsed MIDI of one split.

    preload=True reads everything into RAM up front (training). preload=False
    loads files lazily (handy for generating from a single file).
    """

    def __init__(self, root, split, preload=True, workers=16):
        self.root = root
        self.rows = read_index(root, split)
        self.sr = int(self.rows[0]["sr"])
        self.lengths = np.array([int(r["n_samples"]) for r in self.rows])
        self._audio, self._perf = {}, {}
        self.pre = 0  # samples of extra audio before each clip (to warm up a filter bank)
        if not preload:
            return

        t0 = time.time()
        self.starts = np.concatenate([[0], np.cumsum(self.lengths)])
        self.all_audio = np.empty(self.starts[-1], np.int16)
        for i, r in enumerate(self.rows):
            a = np.load(os.path.join(root, "audio", r["id"] + ".npy"))
            assert len(a) == self.lengths[i], f"{r['id']}: length mismatch with index.csv"
            self.all_audio[self.starts[i]:self.starts[i + 1]] = a
            self._audio[i] = self.all_audio[self.starts[i]:self.starts[i + 1]]
        t1 = time.time()
        paths = [self._midi_path(i) for i in range(len(self.rows))]
        with Pool(workers) as pool:
            for i, perf in enumerate(pool.map(load_performance, paths, chunksize=4)):
                self._perf[i] = perf
        print(f"{split}: {len(self.rows)} files, {self.starts[-1] / self.sr / 3600:.1f} h, "
              f"{self.all_audio.nbytes / 2**30:.1f} GiB audio read in {t1 - t0:.0f}s, "
              f"MIDI parsed in {time.time() - t1:.0f}s", flush=True)

    def _midi_path(self, i):
        return os.path.join(self.root, "midi", self.rows[i]["id"] + ".midi")

    def audio(self, i):
        if i not in self._audio:
            path = os.path.join(self.root, "audio", self.rows[i]["id"] + ".npy")
            self._audio[i] = np.load(path, mmap_mode="r")
        return self._audio[i]

    def perf(self, i):
        if i not in self._perf:
            self._perf[i] = load_performance(self._midi_path(i))
        return self._perf[i]

    def clip(self, i, start, n):
        """Audio samples start-1 .. start+n-1 and the events for start .. start+n-1."""
        a = self.audio(i)[start - 1:start + n].astype(np.float32) / 32768
        ev = clip_events(self.perf(i), start / self.sr, (start + n) / self.sr)
        out = dict(prev=a[:-1], target=a[1:], ev=ev)
        if self.pre:  # audio start-pre .. start-1, zero before the file starts
            seg = self.audio(i)[max(0, start - self.pre):start].astype(np.float32) / 32768
            out["pre"] = np.concatenate([np.zeros(self.pre - len(seg), np.float32), seg])
        return out

    def random_clip(self, rng, n):
        """A clip of n samples, uniform over all valid start positions."""
        ok = self.lengths > n + 1
        weights = np.where(ok, self.lengths - n - 1, 0)
        i = rng.choices(range(len(self.rows)), weights)[0]
        return self.clip(i, rng.randrange(1, self.lengths[i] - n), n)


def collate(items):
    out = dict(prev=torch.from_numpy(np.stack([x["prev"] for x in items])),
               target=torch.from_numpy(np.stack([x["target"] for x in items])),
               ev={k: torch.from_numpy(v)
                   for k, v in collate_events([x["ev"] for x in items]).items()})
    if "pre" in items[0]:
        out["pre"] = torch.from_numpy(np.stack([x["pre"] for x in items]))
    return out


def random_batches(corpus, n, batch_size, seed=0):
    """Endless stream of random batches."""
    rng = random.Random(seed)
    while True:
        yield collate([corpus.random_clip(rng, n) for _ in range(batch_size)])


def fixed_batches(corpus, n, n_clips, batch_size, seed=1234):
    """A deterministic list of batches, for validation."""
    rng = random.Random(seed)
    items = [corpus.random_clip(rng, n) for _ in range(n_clips)]
    return [collate(items[j:j + batch_size]) for j in range(0, len(items), batch_size)]
