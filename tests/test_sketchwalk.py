"""Run with: python -m pytest tests   (or: python tests/test_sketchwalk.py)"""
import os, sys, tempfile, threading
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import sketchwalk

rng = np.random.default_rng(0)


def cloud(n, d, k=50, seed=0):
    g = np.random.default_rng(seed)
    basis = g.normal(size=(min(d, 24), d))
    c = np.random.default_rng(99).normal(size=(k, min(d, 24))) * 2
    return ((c[g.integers(0, k, n)] + g.normal(size=(n, min(d, 24)))) @ np.random.default_rng(98).normal(size=(min(d, 24), d)) / d ** .5 + .05 * g.normal(size=(n, d))).astype("f4")


def truth(x, q, k, ok=None):
    d = ((q ** 2).sum(1)[:, None] + (x ** 2).sum(1)[None] - 2 * q @ x.T)
    if ok is not None:
        d[:, ~ok] = np.inf
    return np.argsort(d, 1)[:, :k], d


def recall(ids, gt):
    return np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(ids, gt)])


def test_shapes_and_dimensions():
    for d in (7, 16, 31, 100, 129, 200, 384, 1000):
        x, q = cloud(3000, d), cloud(50, d, seed=1)
        ix = sketchwalk.Index(x)
        ids, ds = ix.search(q, 10, slack=.3, exact=True)
        gt, true = truth(x, q, 10)
        want, got = np.take_along_axis(true, gt, 1), np.take_along_axis(true, ids, 1)
        good = (got <= want[:, -1:] * 1.0001 + 1e-4).mean()
        assert good > .97, (d, good)
        assert np.allclose(ds, got, rtol=.01, atol=1e-3 * want.mean() + 1e-5), d
        assert (np.diff(ds, axis=1) >= 0).all()


def test_bytes_are_exact():
    x = np.clip(cloud(5000, 128) * 60 + 128, 0, 255).round()
    ids, ds = sketchwalk.Index(x).search(x[:200], 1, slack=.2)
    assert (ids[:, 0] == np.arange(200)).all() and (ds == 0).all()


def test_tiny_and_empty():
    e = sketchwalk.Index()
    assert len(e) == 0
    for n in (1, 2, 3, 40, 65, 200):
        x = cloud(n, 20)
        ids, ds = sketchwalk.Index(x).search(x, 5)
        assert (ids[:, 0] == np.arange(n)).all(), n
        assert (ids[:, min(n, 5):] == -1).all() and np.isinf(ds[:, min(n, 5):]).all()
    dup = np.ones((500, 32), "f4")
    ids, _ = sketchwalk.Index(dup).search(dup[:3], 10)
    assert all(len(set(r)) == 10 for r in ids)


def test_add_in_batches():
    x, q = cloud(20000, 64), cloud(200, 64, seed=1)
    ix = sketchwalk.Index(x[:8000])
    got = [ix.add(x[i:i + 500]) for i in range(8000, 20000, 500)]
    assert (np.concatenate(got) == np.arange(8000, 20000)).all() and len(ix) == 20000
    assert recall(ix.search(q, 10, slack=.2)[0], truth(x, q, 10)[0]) > .97


def test_delete_compact_reuse():
    x, q = cloud(12000, 48), cloud(200, 48, seed=1)
    ix = sketchwalk.Index(x)
    gone = rng.choice(12000, 6000, replace=False)
    assert ix.delete(gone) == 6000 and ix.delete(gone) == 0 and ix.delete([-1, 10 ** 9]) == 0 and len(ix) == 6000
    ok = np.ones(12000, bool); ok[gone] = False
    gt = truth(x, q, 10, ok)[0]
    ids = ix.search(q, 10, slack=.2)[0]
    assert ok[ids].all() and recall(ids, gt) > .97
    assert ix.compact() == 6000 and ix.compact() == 0
    ids = ix.search(q, 10, slack=.2)[0]
    assert ok[ids].all() and recall(ids, gt) > .96
    new = cloud(7000, 48, seed=5)
    at = ix.add(new)
    assert len(set(at)) == 7000 and ix.slots == 13000 and not ok[at[at < 12000]].any()
    y = np.zeros((13000, 48), "f4"); y[:12000] = x; y[at] = new
    assert recall(ix.search(q, 10, slack=.2)[0], truth(y, q, 10)[0]) > .96


def test_delete_everything_then_start_again():
    x = cloud(3000, 32)
    for tidy in (False, True):
        ix = sketchwalk.Index(x)
        ix.delete(np.arange(3000))
        assert (ix.search(x[:5], 3)[0] == -1).all()
        if tidy:
            ix.compact()
        at = ix.add(x)
        assert (ix.search(x[:100], 1, slack=.2)[0][:, 0] == at[:100]).mean() > .98


def test_filters():
    x, q = cloud(30000, 64), cloud(100, 64, seed=1)
    ix = sketchwalk.Index(x)
    for share in (.5, .1, .03, .005, .0001):
        ok = rng.random(30000) < share
        ids = ix.search(q, 10, slack=.2, filter=ok)[0]
        n = min(10, ok.sum())
        assert ok[ids[:, :n]].all() and (ids[:, n:] == -1).all()
        assert recall(ids[:, :n], truth(x, q, n, ok)[0]) > .96, share
    assert set(ix.search(q[0], 3, filter=[5, 9])[0]) == {5, 9, -1}
    assert (ix.search(q, 3, filter=np.zeros(30000, bool))[0] == -1).all()


def test_save_load():
    for x in (cloud(5000, 200), rng.integers(0, 256, (5000, 96)).astype("f4")):
        ix = sketchwalk.Index(x); ix.delete(range(100)); ix.compact(); ix.delete(range(100, 150))
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "a.sw"); ix.save(p); iy = sketchwalk.Index.load(p)
            assert len(iy) == len(ix) == 4850
            a, b = ix.search(x[:300], 10), iy.search(x[:300], 10)
            assert (a[0] == b[0]).all() and (a[1] == b[1]).all()
            iy.add(x[:120]); assert len(iy) == 4970
            data = open(p, "rb").read()
            for bad in (b"", b"hello", data[:50], data[:-9], b"X" + data[1:]):
                open(p, "wb").write(bad)
                try: sketchwalk.Index.load(p)
                except RuntimeError: continue
                raise AssertionError("loaded a damaged file")


def test_cosine():
    x, q = cloud(8000, 100) * rng.random((8000, 1)).astype("f4") * 9, cloud(100, 100, seed=1)
    ids, ds = sketchwalk.Index(x, metric="cosine").search(q, 10, slack=.3, exact=True)
    s = (q / np.linalg.norm(q, axis=1)[:, None]) @ (x / np.linalg.norm(x, axis=1)[:, None]).T
    assert recall(ids, np.argsort(-s, 1)[:, :10]) > .97
    assert np.allclose(ds, 1 - np.take_along_axis(s, ids, 1), rtol=.01, atol=1e-3)


def test_threads_agree_and_can_share():
    x, q = cloud(20000, 64), cloud(1000, 64, seed=1)
    ix = sketchwalk.Index(x)
    want = ix.search(q, 10, threads=1)[0]
    assert (ix.search(q, 10, threads=4)[0] == want).all()
    one = np.array([ix.search(v, 10)[0] for v in q[:200]])
    assert (one == want[:200]).all()
    bad = []
    def ask():
        for _ in range(20):
            ids = ix.search(q[:100], 10)[0]
            if (ids < 0).any(): bad.append(1)
    ts = [threading.Thread(target=ask) for _ in range(4)]
    [t.start() for t in ts]
    for i in range(5): ix.add(cloud(300, 64, seed=10 + i))
    [t.join() for t in ts]
    assert not bad and len(ix) == 21500


def test_wild_vectors():
    x, q = cloud(20000, 96), cloud(100, 96, seed=1)
    for many, factor in ((1, 30), (1, 1e4), (200, 50)):        # a few vectors far longer than the rest
        y = x.copy(); y[:many] *= factor
        ix = sketchwalk.Index(y)
        ids, ds = ix.search(q, 10, slack=.3, exact=True)
        gt, true = truth(y, q, 10)
        assert (ids >= many).all() and recall(ids, gt) > .97, (many, factor)
        assert np.allclose(ds, np.take_along_axis(true, ids, 1), rtol=.01), (many, factor)
        assert ix.search(y[0], 1, slack=.3)[0][0] == 0         # and they can still be found themselves
    ix = sketchwalk.Index(x); ix.add(x[:5] * 1000)             # the same when they arrive later
    ids = ix.search(q, 10, slack=.3)[0]
    assert (ids < 20000).all() and recall(ids, truth(x, q, 10)[0]) > .97
    b = np.clip(cloud(5000, 128) * 60 + 128, 0, 255).round(); b[3] = 9000
    assert (sketchwalk.Index(b).search(b[10:200], 1, slack=.3)[0][:, 0] == np.arange(10, 200)).all()
    g = np.random.default_rng(4)
    for x, q in ((g.standard_t(3, (20000, 48)), g.standard_t(3, (100, 48))), (cloud(20000, 48) * g.lognormal(0, 2, (20000, 1)), cloud(100, 48, seed=1) * g.lognormal(0, 2, (100, 1)))):
        x, q = x.astype("f4"), q.astype("f4")
        assert recall(sketchwalk.Index(x).search(q, 10, slack=2)[0], truth(x.astype("f8"), q.astype("f8"), 10)[0]) > .9


def test_many_results():
    x, q = cloud(20000, 64), cloud(100, 64, seed=1)
    ix = sketchwalk.Index(x)
    for k in (100, 700, 3000):                                  # the list of nodes still to visit grows very long
        ids, ds = ix.search(q, k, slack=.3, exact=True)
        assert recall(ids, truth(x, q, k)[0]) > .97, k
        assert all(len(set(r)) == k for r in ids) and (np.diff(ds, axis=1) >= 0).all()
    assert (ix.search(q, 100, slack=-.3)[0] >= 0).all()
    same = np.repeat(x[:20], 1000, 0)                           # nothing but ties
    ids, ds = sketchwalk.Index(same).search(x[:20], 100, slack=.1)
    assert (ids // 1000 == np.arange(20)[:, None]).all() and all(len(set(r)) == 100 for r in ids)


def test_every_vector_can_be_reached():
    """Pruning used to leave a few vectors with nothing pointing at them, so no search could return them."""
    rng = np.random.default_rng(11)
    centres = rng.standard_normal((40, 48)).astype(np.float32) * 3
    x = (centres[rng.integers(0, 40, 30000)] + rng.standard_normal((30000, 48)) * rng.uniform(.2, 2, (30000, 1))).astype(np.float32)
    x *= rng.uniform(.5, 2, (30000, 1)).astype(np.float32)                 # mixed lengths, the hard case
    for metric in ("l2", "cosine"):
        ix = sketchwalk.Index(x[:20000], metric=metric)
        ix.add(x[20000:])
        assert ix._core.repair() == 0, metric                              # nothing left for a second walk to find
        ix.delete(np.arange(0, 30000, 7)); ix.compact()
        assert ix._core.repair() == 0, metric


def test_bad_input():
    ix = sketchwalk.Index(cloud(500, 32))
    for f in (lambda: ix.search(np.zeros((2, 31))), lambda: ix.search(np.full((1, 32), np.nan)), lambda: ix.search(np.zeros((1, 32)), k=0), lambda: ix.add(np.zeros((2, 3, 32))),
              lambda: ix.search(np.zeros((1, 32)), filter=np.ones(3, bool)), lambda: ix.search(np.zeros((1, 32)), filter=[500]), lambda: sketchwalk.Index(metric="ip")):
        try: f()
        except ValueError: continue
        raise AssertionError("accepted bad input")
    assert ix.search(np.zeros((0, 32)))[0].shape == (0, 10)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("passed", name, flush=True)
