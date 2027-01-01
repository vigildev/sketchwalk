"""The table and chart: every engine loaded together, taking turns for 9 rounds at the settings bench.py chose. Usage: python final.py DATASET"""
import sys, os, time, json
os.environ['OMP_NUM_THREADS'] = '4'
import numpy as np
D = os.environ.get('DATA', 'data'); sys.path.insert(0, os.environ.get('PKG', '..')); R = os.environ.get('RESULTS', 'results')
import sketchwalk, faiss, hnswlib
from rabitqlib import SymqgIndex
ds = sys.argv[1]; x = np.load(f'{D}/{ds}_b.npy'); q = np.load(f'{D}/{ds}_q.npy'); H = len(q) // 2
gd = np.load(f'{D}/{ds}_gd.npy')[H:][:3000, 9]; qt = np.ascontiguousarray(q[H:][:3000])
def rec(I): return float(np.mean([(((x[np.unique(r[r >= 0])] - qt[i]) ** 2).sum(1) <= gd[i] * (1 + 1e-5) + 1e-6).sum() / 10 for i, r in enumerate(np.asarray(I))]))
g, o = json.load(open(f'{R}/{ds}_graph.json')), json.load(open(f'{R}/{ds}_other.json'))
ours = sketchwalk.Index(x); E = {'sketchwalk2': lambda p: ours.search(qt, 10, slack=p)[0]}; sy = {}
for b in {max((32, 8), key=lambda b: g[f'{T}|symphonyqg{b}']['qps']) for T in (.95, .99)}:
    s = SymqgIndex(x.shape[1], nbits=b, max_degree=32, ef_construction=200, seed=7); s.add(x, num_threads=4); sy[f'symphonyqg{b}'] = s
faiss.omp_set_num_threads(1); iv = faiss.read_index(f"{D}/{ds}_{'fs192' if ds == 'oai' else 'fs1k'}.faiss"); fl = faiss.read_index(f'{D}/{ds}_flat.faiss'); hl = hnswlib.Index('l2', x.shape[1]); hl.load_index(f'{D}/{ds}_hnswlib.bin'); hl.set_num_threads(1)
def f_iv(p): iv.k_factor, faiss.downcast_index(iv.base_index).nprobe = p; return iv.search(qt, 10)[1]
def f_fl(p): fl.hnsw.efSearch = p; return fl.search(qt, 10)[1]
def f_hl(p): hl.set_ef(p); return hl.knn_query(qt, 10, num_threads=1)[0].astype('i8')
E.update({n: (lambda w, s=s: s.search(qt, 10, w, num_threads=1)[0]) for n, s in sy.items()}); E.update(faiss_ivfpq_fastscan=f_iv, faiss_hnsw=f_fl, hnswlib=f_hl); out = {}
for T in (.95, .99):
    P = {n: (g if n[:2] == 'sy' else o)[f'{T}|{n}']['setting'] for n in E}; Q = {n: [] for n in E}
    for r in range(10):
        for n in E: t = time.perf_counter(); E[n](P[n]); Q[n].append(len(qt) / (time.perf_counter() - t))
    for n in E:
        z = np.array(Q[n][1:]); out[f'{T}|{n}'] = dict(setting=P[n], recall=round(rec(E[n](P[n])), 4), qps=int(np.median(z)), lo=int(z.min()), hi=int(z.max()), ours_over_it=round(float(np.median(np.array(Q['sketchwalk2'][1:]) / z)), 2)); print(ds, T, n, out[f'{T}|{n}'], flush=True)
json.dump(out, open(f'{R}/{ds}_final.json', 'w'), indent=1)
