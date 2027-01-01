"""Head to head, one search thread, engines taking turns for 7 rounds, medians and per-round ratios.
For every engine: the fastest setting that reaches the recall target. Rivals may miss the target by 0.002, ours may not.
Usage: python bench.py DATASET GROUP      (a dataset is NAME_b.npy, NAME_q.npy and NAME_gd.npy in $DATA)"""
import sys, os, time, json
os.environ['OMP_NUM_THREADS'] = '4'
import numpy as np
D = os.environ.get('DATA', 'data'); sys.path.insert(0, os.environ.get('PKG', '..'))
import sketchwalk
ds, group = sys.argv[1:3]
x = np.load(f'{D}/{ds}_b.npy'); q = np.load(f'{D}/{ds}_q.npy'); H = len(q) // 2
gd = np.load(f'{D}/{ds}_gd.npy')[H:][:3000, 9]; qt = np.ascontiguousarray(q[H:][:3000]); out = {}
def rec(I):
    I = np.asarray(I); r = 0
    for i, row in enumerate(I):
        row = np.unique(row[row >= 0]); r += (((x[row] - qt[i]) ** 2).sum(1) <= gd[i] * (1 + 1e-5) + 1e-6).sum() / 10
    return r / len(I)
E = {}                                                    # name -> (search(setting), list of setting lists, slow to fast ordering inside each)
def built(n, t): out[f'build|{n}'] = round(time.time() - t, 1); print(ds, 'build', n, out[f'build|{n}'], 's on 4 threads', flush=True)
t = time.time(); ours = sketchwalk.Index(x); built('sketchwalk2', t); print('sketch', ours._core.sketch, 'bytes per vector', ours.bytes_per_vector, flush=True)
E['sketchwalk2'] = (lambda p: ours.search(qt, 10, slack=p)[0], [[.01 * 1.09 ** i for i in range(48)]])
grid = [int(10 * 1.06 ** i) for i in range(75)]
if group == 'graph':
    from rabitqlib import SymqgIndex
    for bits in (32, 8):
        t = time.time(); s = SymqgIndex(x.shape[1], nbits=bits, max_degree=32, ef_construction=200, seed=7); s.add(x, num_threads=4); built(f'symphonyqg{bits}', t)
        E[f'symphonyqg{bits}'] = (lambda w, s=s: s.search(qt, 10, w, num_threads=1)[0], [grid])
else:
    import faiss, hnswlib
    faiss.omp_set_num_threads(1)
    def ivf(ix): 
        b = faiss.downcast_index(ix.base_index)
        def f(p): ix.k_factor, b.nprobe = p; return ix.search(qt, 10)[1]
        return f
    def hn(ix, k=None):
        b = faiss.downcast_index(ix.base_index) if k else ix
        def f(p):
            if k: ix.k_factor = p[0]; b.hnsw.efSearch = p[1]
            else: b.hnsw.efSearch = p
            return ix.search(qt, 10)[1]
        return f
    n = 'fs192' if ds == 'oai' else 'fs1k'; E['faiss_ivfpq_fastscan'] = (ivf(faiss.read_index(f'{D}/{ds}_{n}.faiss')), [[(k, int(8 * 1.12 ** i)) for i in range(34)] for k in (3, 5, 7, 10, 15, 20)])
    if ds == 'oai': E['faiss_hnsw_rabitq'] = (hn(faiss.read_index(f'{D}/{ds}_hrq.faiss'), 1), [[(k, w) for w in grid] for k in (3, 4, 6)])
    E['faiss_hnsw'] = (hn(faiss.read_index(f'{D}/{ds}_flat.faiss')), [grid])
    h = hnswlib.Index('l2', x.shape[1]); h.load_index(f'{D}/{ds}_hnswlib.bin'); h.set_num_threads(1)
    def hs(w): h.set_ef(w); return h.knn_query(qt, 10, num_threads=1)[0].astype('i8')
    E['hnswlib'] = (hs, [grid])
def secs(f, p): t = time.perf_counter(); f(p); return time.perf_counter() - t
for T in (.95, .99):
    S = {}
    for n, (f, lists) in E.items():
        ok = []; need = T if n == 'sketchwalk2' else T - .002
        for l in lists:                                   # recall rises along each list, so bisect
            if rec(f(l[-1])) < need: continue
            a, b = -1, len(l) - 1
            while b - a > 1:
                m = (a + b) // 2
                if rec(f(l[m])) >= need: b = m
                else: a = m
            ok.append(l[b])
        if ok: S[n] = ok[0] if len(ok) == 1 else min(ok, key=lambda p: min(secs(f, p), secs(f, p)))
    Q = {n: [] for n in S}
    for _ in range(7):
        for n, p in S.items(): Q[n].append(len(qt) / secs(E[n][0], p))
    for n, p in S.items():
        o = dict(setting=p, recall=round(float(rec(E[n][0](p))), 4), qps=int(np.median(Q[n])), lo=int(min(Q[n])), hi=int(max(Q[n])), ours_over_it=round(float(np.median(np.array(Q['sketchwalk2']) / np.array(Q[n]))), 2)); out[f'{T}|{n}'] = o
        print(ds, T, n, o, flush=True)
    json.dump(out, open(f'results/{ds}_{group}.json', 'w'), indent=1)
