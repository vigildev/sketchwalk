"""One question at a time, and more cores. Usage: python extra.py DATASET"""
import sys, os, time, json
os.environ['OMP_NUM_THREADS'] = '4'
import numpy as np
D = os.environ.get('DATA', 'data'); sys.path.insert(0, os.environ.get('PKG', '..'))
import sketchwalk
from rabitqlib import SymqgIndex
ds = sys.argv[1]; prev = json.load(open(f'results/{ds}_graph.json'))
x = np.load(f'{D}/{ds}_b.npy'); q = np.load(f'{D}/{ds}_q.npy'); H = len(q) // 2; qt = np.ascontiguousarray(q[H:][:3000]); out = {}
a = sketchwalk.Index(x); s = SymqgIndex(x.shape[1], nbits=8 if ds == 'oai' else 32, max_degree=32, ef_construction=200, seed=7); s.add(x, num_threads=4); nm = 'symphonyqg8' if ds == 'oai' else 'symphonyqg32'
for T in ('0.95', '0.99'):
    pa, pb = prev[T + '|sketchwalk2']['setting'], prev[f'{T}|{nm}']['setting']; A, B = [], []; big = np.tile(qt, (4, 1))
    for _ in range(3):
        for f, L in ((lambda v: a._core.search(v, 10, pa, None, 1, False), A), (lambda v: s.search(v, 10, pb, num_threads=1), B)):
            for i in range(0, 1500): t = time.perf_counter(); f(qt[i:i + 1]); L.append(time.perf_counter() - t)
    r = dict(ours_us=round(np.median(A) * 1e6, 1), symphonyqg_us=round(np.median(B) * 1e6, 1), ours_p99=round(np.quantile(A, .99) * 1e6, 1), symphonyqg_p99=round(np.quantile(B, .99) * 1e6, 1))
    for n, f in (('ours', lambda k: a.search(big, 10, pa, threads=k)), ('symphonyqg', lambda k: s.search(big, 10, pb, num_threads=k))):
        for k in (1, 2, 4): r[f'{n}_{k}_threads'] = int(len(big) / min((lambda t: (f(k), time.perf_counter() - t)[1])(time.perf_counter()) for _ in range(5)))
    out[T] = r; print(ds, T, r, flush=True)
json.dump(out, open(f'results/{ds}_extra.json', 'w'), indent=1)
