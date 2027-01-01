"""Download both datasets (about 2.5 GB) into data/ and compute the true nearest neighbours. Needs pyarrow and faiss-cpu."""
import json, os, time, urllib.request, urllib.error, numpy as np, pyarrow.parquet as pq, faiss
os.makedirs('data', exist_ok=True); HF = 'https://huggingface.co/'; faiss.omp_set_num_threads(4)
def patient(f, url, *a):
    for wait in (10, 30, 90, 270, 0):                               # the host turns people away when it is busy
        try: return f(url, *a)
        except urllib.error.HTTPError as e:
            if e.code != 429 or not wait: raise
            time.sleep(wait)
def files(repo): return sorted(s['rfilename'] for s in json.load(patient(urllib.request.urlopen, f'{HF}api/datasets/{repo}'))['siblings'])
def column(repo, name, col):
    p = 'data/' + os.path.basename(name)
    if not os.path.exists(p): print('downloading', name, flush=True); patient(urllib.request.urlretrieve, f'{HF}datasets/{repo}/resolve/main/{name}', p + '.part'); os.rename(p + '.part', p)
    out = []
    for b in pq.ParquetFile(p).iter_batches(20000, columns=[col]):
        a = b.column(0); out.append(a.flatten().to_numpy(zero_copy_only=False).astype('f4').reshape(len(a), -1))
    return np.concatenate(out)
def save(n, b, q):
    ix = faiss.IndexFlatL2(b.shape[1]); ix.add(b); D, I = ix.search(q, 100)
    for k, v in dict(b=b, q=q, gt=I[:, :10], gd=D[:, :10], gd100=D).items(): np.save(f'data/{n}_{k}.npy', v)
    print(n, b.shape, q.shape, flush=True)
r = 'open-vdb/sift-128-euclidean'; f = files(r)
save('sift', *[column(r, next(x for x in f if x.startswith(k + '/')), 'emb') for k in ('train', 'test')])
r = 'KShivendu/dbpedia-entities-openai-1M'                          # the first six of 26 files
o = np.concatenate([column(r, x, 'openai') for x in [x for x in files(r) if x.endswith('.parquet')][:6]]); p = np.random.default_rng(0).permutation(len(o))
save('oai', o[p[4000:]], o[p[:4000]])
