import faiss,numpy as np,time,sys
faiss.omp_set_num_threads(4)
ds=sys.argv[1];x=np.load('data/'+ds+'_b.npy');d=x.shape[1]
C=1024 if ds=='oai' else 4096
L=[('hrq','HNSW32_RaBitQ,RFlat'),('hrq4','HNSW32_RaBitQ4,RFlat'),('rqfs',f'IVF{C},RaBitQfs,RFlat'),('rqfs4',f'IVF{C},RaBitQfs4,RFlat')]+([('fs192','IVF1024,PQ192x4fs,RFlat'),('fs768','IVF1024,PQ768x4fs,RFlat'),('fs2k','IVF2048,PQ384x4fs,RFlat')] if ds=='oai' else [('fs32','IVF4096,PQ32x4fs,RFlat'),('fs1k','IVF1024,PQ64x4fs,RFlat')])
for k,n in L:
    try:
        t=time.time();ix=faiss.index_factory(d,n)
        b=faiss.downcast_index(ix.base_index)
        if 'HNSW' in n:b.hnsw.efConstruction=200
        tr=x[np.random.default_rng(1).permutation(len(x))[:200000]];ix.train(tr);ix.add(x);faiss.write_index(ix,f'data/{ds}_{k}.faiss');print(ds,k,n,round(time.time()-t),flush=True)
    except Exception as e:print('ERR',n,str(e)[-200:],flush=True)
print('DONE',ds)
