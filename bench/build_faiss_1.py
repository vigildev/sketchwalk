import faiss,hnswlib,numpy as np,time,sys
faiss.omp_set_num_threads(4)
def b(tag,name,x,metric=faiss.METRIC_L2,efc=200):
    t=time.time();ix=faiss.index_factory(x.shape[1],name,metric)
    base=ix
    if 'HNSW' in name: ix.hnsw.efConstruction=efc
    if 'IVF' in name:
        n=min(len(x),200000);ix.train(x[np.random.default_rng(1).permutation(len(x))[:n]])
    else: ix.train(x[:200000])
    ix.add(x);faiss.write_index(ix,'data/'+tag);print(tag,name,round(time.time()-t),flush=True)
for ds in('oai','sift'):
    x=np.load('data/'+ds+'_b.npy');d=x.shape[1]
    if ds=='oai':L=[('fs','IVF1024,PQ384x4fs,RFlat'),('rq','IVF1024,RaBitQ,RFlat'),('sq','HNSW32_SQ8'),('flat','HNSW32,Flat')]
    else:L=[('fs','IVF4096,PQ64x4fs,RFlat'),('sq','HNSW32_SQ8'),('flat','HNSW32,Flat')]
    for k,n in L:
        try:b(f'{ds}_{k}.faiss',n,x)
        except Exception as e:print('ERR',n,str(e)[:200],flush=True)
    t=time.time();h=hnswlib.Index('l2',d);h.init_index(len(x),M=16,ef_construction=200);h.add_items(x,num_threads=4);h.save_index('data/'+ds+'_hnswlib.bin');print(ds,'hnswlib M16',round(time.time()-t),flush=True)
print('DONE')
