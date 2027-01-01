"""Sketchwalk: a small, fast vector search engine. See README.md."""
import os
import numpy as np
from . import _core

__all__ = ["Index", "kernel"]
kernel = _core.kernel  # which hand-written inner loops this build uses


def _basis(x, sketch):
    """Directions to sketch along: the top principal axes, then a random turn so that every bit carries equal weight."""
    n, d = x.shape
    s = np.asarray(x[np.random.default_rng(0).choice(n, min(n, 40000), replace=False)], np.float64)
    s = s - s.mean(0)
    r = np.linalg.norm(s, axis=1)
    usual = r <= 10 * np.median(r)          # a few wildly long vectors must not choose the directions
    if not usual.all():
        s = s[usual] - s[usual].mean(0)
    w, v = np.linalg.eigh(s.T @ s / max(1, len(s)))
    w, v = np.maximum(w[::-1], 0), v[:, ::-1]
    bits = 2 if d <= 192 else 1
    if sketch:
        h = int(sketch)
    elif bits == 2:
        h = max(16, d // 16 * 16)
    else:                                   # enough axes for 7/8 of the variance
        kept = np.cumsum(w) / max(w.sum(), 1e-30)
        h = min(max(128, -(-(int(np.searchsorted(kept, 0.875)) + 1) // 64) * 64), d // 16 * 16, 1024)
    if h % 16 or not 16 <= h <= 2048 or (h > d and h != 16):
        raise ValueError("sketch must be a multiple of 16, at most the dimension")
    turn = np.linalg.qr(np.random.default_rng(1).normal(size=(h, h)))[0]
    return (turn[:, :min(h, d)] @ v[:, :min(h, d)].T).astype(np.float32), bits


class Index:
    """Approximate nearest neighbours.

    Index(data)                      build from an (n, d) array
    Index()                          start empty; the first add() decides the dimension and trains the sketches,
                                     so make that first batch large and typical of the rest
    metric: "l2" (squared distance) or "cosine" (1 - cosine similarity)
    """

    def __init__(self, data=None, metric="l2", links=32, sketch=None, threads=None):
        if metric not in ("l2", "cosine"):
            raise ValueError('metric must be "l2" or "cosine"')
        if links not in (32, 64):
            raise ValueError("links must be 32 or 64")
        self.metric, self.links, self.sketch = metric, links, sketch
        self.threads = threads or os.cpu_count() or 1
        self._core = _core.Core()
        if data is not None:
            self.add(data)

    def _check(self, x):
        x = np.ascontiguousarray(x, np.float32)
        if x.ndim == 1:
            x = x[None]
        if x.ndim != 2 or (self._core.dim and x.shape[1] != self._core.dim) or not 1 <= x.shape[1] <= 8192:
            raise ValueError(f"expected vectors of dimension {self._core.dim or '1 to 8192'}, got shape {x.shape}")
        if not np.isfinite(x).all():
            raise ValueError("vectors must not contain NaN or infinity")
        if self.metric == "cosine":
            x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30)
        return x

    def add(self, x):
        """Add vectors and return their ids. Ids of compacted deletions are handed out again."""
        x = self._check(x)
        if not len(x):
            return np.empty(0, np.int64)
        if not self._core.dim:
            basis, bits = _basis(x, self.sketch)
            self._core.train(x, basis, self.links, bits)
        return self._core.add(x, self.threads)

    def search(self, q, k=10, slack=0.05, filter=None, threads=1, exact=False):
        """Return (ids, distances), each (len(q), k). Missing results are -1 and infinity.

        slack   the speed and accuracy knob: stop once the best guess left is more than (1 + slack) times
                further than the k-th result. 0.02 is quick, 0.05 is a good default, 0.2 is very thorough.
                For k of 100 or so, 0 to 0.1 covers 97% to 99% recall, and a little below zero is quicker still.
        filter  boolean array with one entry per slot (len = index.slots), or an array of allowed ids
        exact   re-measure every returned distance at 16 bits. Without it, distances carry a small rounding error
                (8-bit values) and only near-ties for the last place are measured again
        """
        single = np.ndim(q) == 1
        q = self._check(q)
        if k < 1 or k > 10000 or not slack > -1:
            raise ValueError("k must be 1 to 10000 and slack must be above -1")
        if filter is not None:
            f = np.asarray(filter)
            if f.dtype != bool:
                ids = f.astype(np.int64)
                if ids.size and (ids.min() < 0 or ids.max() >= self.slots):
                    raise ValueError("the filter holds an id that is not in the index")
                f = np.zeros(self.slots, bool)
                f[ids] = True
            if f.shape != (self.slots,):
                raise ValueError(f"the filter must have {self.slots} entries")
            filter = np.packbits(f, bitorder="little")
        ids, ds = self._core.search(q, k, min(slack, 10.0), filter, threads or self.threads, exact)
        if self.metric == "cosine":
            ds = ds / 2
        return (ids[0], ds[0]) if single else (ids, ds)

    def delete(self, ids):
        """Stop returning these ids from now on. Returns how many were present."""
        return self._core.remove(np.atleast_1d(np.asarray(ids, np.int64)))

    def compact(self):
        """Repair the graph around deleted vectors and free their slots. Returns how many were freed."""
        return self._core.compact(self.threads)

    def save(self, path):
        """Write the whole index to one file. Remember the metric: load() needs to be told it."""
        self._core.save(os.fspath(path))

    @classmethod
    def load(cls, path, metric="l2", threads=None):
        self = cls(metric=metric, threads=threads)
        self._core.load(os.fspath(path))
        self.sketch = self._core.sketch[0]
        return self

    def __len__(self):
        return self._core.live

    slots = property(lambda self: self._core.slots, doc="ids run from 0 to slots - 1, including deleted ones")
    dim = property(lambda self: self._core.dim)
    bytes_per_vector = property(lambda self: self._core.bytes_per_vector)
