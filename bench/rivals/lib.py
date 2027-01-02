"""Opens and builds every engine compared. Names: sw (Sketchwalk), sqBITS_rLINKS_eEFFORT (SymphonyQG), gingALPHA (GINGER), svs_lean_64 and
svs_lv48_64 (Intel SVS), glass_32_SQ4U and _SQ8U, pynn_sq4_p90 and pynn_sq8_none (PyNNDescent), pag_EFFORT_LINKS_LEVELS (PAG), fa_ivf192, fa_ivf64, fa_hnsw, fp_32_SQ8 and fp_32_Flat (FAISS).
Add @one to sw or sq... to ask one question at a time."""
import os,sys
K=int(__import__('os').environ.get('K','10'))
import os,sys,time,numpy as np,importlib.util,re
HERE=os.path.dirname(os.path.abspath(__file__))
DATA=os.environ.get('DATA',HERE+'/../data')+'/';IX=os.environ.get('INDEX',HERE+'/../indexes')+'/';GLASS=os.environ.get('GLASS','')   # GLASS: pyglass/python, if built from source
os.makedirs(IX,exist_ok=True)
def data(ds):
    D=DATA;return np.load(D+ds+'_b.npy',mmap_mode='r'),np.load(D+ds+'_q.npy'),np.load(D+ds+'_gt.npy'),(np.load(D+ds+'_gd.npy') if K==10 else np.load(D+ds+f'_gd{K}.npy'))
def sw(where):
    sys.path.insert(0,os.environ.get('PKG',HERE+'/../..'));import sketchwalk;return sketchwalk
geo=lambda a,r,n:sorted({int(round(a*r**i)) for i in range(n)})
SL=[-.3,-.25,-.2,-.16,-.13,-.1,-.08,-.06,-.045,-.03,-.02,-.01,0.]+[.0025*1.17**i for i in range(44)]   # below 0 only matters for the top 100
EF=geo(10,1.15,38)
# each opener returns (search(q,p)->ids, [lists of p slow-rising recall])
def build(ds,e,x):
    f=IX+f'{ds}_{e}';t=time.time()
    if e=='sw': i=sw('sw').Index(x);t=time.time()-t;i.save(f)
    elif e=='sw64': i=sw('sw').Index(x,links=64);t=time.time()-t;i.save(f)
    elif m:=re.fullmatch(r'sq(\d+)_r(\d+)_e(\d+)',e):
        from rabitqlib import SymqgIndex
        b,r,c=map(int,m.groups());i=SymqgIndex(x.shape[1],nbits=b,max_degree=r,ef_construction=c,seed=7);i.add(x,num_threads=4);t=time.time()-t;i.save(f)
    elif m:=re.fullmatch(r'ging(\w*)',e):
        import ginger;cfg=None
        i=ginger.build(x,ginger.SQUARED_L2,alpha=float(m[1])/100 if m[1] else None);t=time.time()-t;i.save(f)
    elif m:=re.fullmatch(r'gv_(\d+)_(\d+)_(\d)_(\d)',e):
        import ginger;c=ginger.recommend_config(x.shape[1],ginger.SQUARED_L2,float(m[2])/100) if hasattr(ginger,'recommend_config') else None
        c=CFG.format(deg=m[1],al=float(m[2])/100,comp='true' if m[3]=='1' else 'false',eb=m[4]);i=ginger.build(x,config=c);t=time.time()-t;i.save(f)
    elif m:=re.fullmatch(r'svs_(\w+)_(\d+)',e):
        import svs;r=int(m[2])
        p=svs.VamanaBuildParameters(graph_max_degree=r,window_size=200,alpha=1.2,max_candidate_pool_size=750)
        g=IX+f'tmp_{ds}.svs'
        if not os.path.exists(g): svs.write_vecs(np.ascontiguousarray(x),g+'.fvecs');svs.convert_vecs_to_svs(g+'.fvecs',g,svs.DataType.float32);os.remove(g+'.fvecs')
        l=svs.VectorDataLoader(g,svs.DataType.float32,dims=x.shape[1])
        L={'lv48':lambda:svs.LVQLoader(l,primary=4,residual=8,strategy=svs.LVQStrategy.Turbo),'lv44':lambda:svs.LVQLoader(l,primary=4,residual=4,strategy=svs.LVQStrategy.Turbo),'lean':lambda:svs.LeanVecLoader(l,leanvec_dims=x.shape[1]//4 if x.shape[1]>1000 else 320,primary_kind=svs.LeanVecKind.lvq4,secondary_kind=svs.LeanVecKind.lvq8),'lean8':lambda:svs.LeanVecLoader(l,leanvec_dims=x.shape[1]//4 if x.shape[1]>1000 else 320,primary_kind=svs.LeanVecKind.lvq8,secondary_kind=svs.LeanVecKind.lvq8)}[m[1]]()
        t=time.time();i=svs.Vamana.build(p,L,svs.DistanceType.L2,num_threads=4);t=time.time()-t;i.save(f+'_c',f+'_g',f+'_d')
    elif m:=re.fullmatch(r'glass_(\d+)',e):
        sys.path.insert(0,GLASS);import glass;g=glass.Index(index_type='HNSW',metric='L2',quant='SQ8U',R=int(m[1]),L=200).build(np.asarray(x));t=time.time()-t;g.save(f)
    elif m:=re.fullmatch(r'pynn_(\w+)_(\w+)',e):
        import pynndescent,pickle,numba;numba.set_num_threads(4);dm=dict(none=None,p90=.9,p80=.8)[m[2]]
        i=pynndescent.NNDescent(np.asarray(x),metric='euclidean',quantization=m[1],quantization_dims=dm,n_jobs=4,random_state=1);i.prepare();t=time.time()-t;pickle.dump(i,open(f,'wb'),protocol=5)
    elif m:=re.fullmatch(r'pag_(\d+)_(\d+)_(\d+)',e):
        import pag;o=pag.BuildOptions();o.index_path=f;o.metric=pag.Metric.L2;o.max_search_k=100;o.ef_construction,o.target_degree,o.projection_levels=map(int,m.groups())
        i=pag.Index();i.build(np.ascontiguousarray(x),o);t=time.time()-t;i.save()
    elif m:=re.fullmatch(r'fp_(\d+)_(Flat|SQ8)',e):
        import faiss;faiss.omp_set_num_threads(4);i=faiss.index_factory(x.shape[1],f'PiPNN{m[1]},{m[2]}');i.pipnn.reservoir_size=max(i.pipnn.reservoir_size,i.pipnn.R)
        if not i.is_trained:i.train(x[:100000])
        i.add(np.ascontiguousarray(x));t=time.time()-t;faiss.write_index(i,f)
    elif e[:3]=='fa_':
        import faiss;faiss.omp_set_num_threads(4);n={'fa_hnsw':'HNSW32,Flat','fa_ivf192':'IVF1024,PQ192x4fs,RFlat','fa_ivf192b':'IVF1024,PQ192x4fs,RFlat','fa_ivf64':'IVF1024,PQ64x4fs,RFlat','fa_ivf240':'IVF2048,PQ240x4fs,RFlat'}[e]
        i=faiss.index_factory(x.shape[1],n)
        if 'HNSW' in n:i.hnsw.efConstruction=200
        i.train(x[np.random.default_rng(1).permutation(len(x))[:200000 if e[-1]=='b' else 100000]]);i.add(x);t=time.time()-t;faiss.write_index(i,f)
    return round(t,1)
def load(ds,e,x):
    f=IX+f'{ds}_{e.split("@")[0]}'
    if e.startswith('sw'):
        w=e.split('@')[1] if '@' in e else 'sw';one=w=='one'
        i=sw(w).Index.load(f);c=i._core
        if one:
            def g(q,p): return np.concatenate([c.search(q[j:j+1],K,p,None,1,False)[0] for j in range(len(q))])
            return g,[SL]
        return (lambda q,p:i.search(q,K,slack=p)[0]),[SL]
    if e.startswith('sq'):
        from rabitqlib import SymqgIndex;i=SymqgIndex.load(f)
        if '@one' in e: return (lambda q,p:np.concatenate([i.search(q[j:j+1],K,p,num_threads=1)[0] for j in range(len(q))])),[[v for v in EF if v>=K]]
        return (lambda q,p:i.search(q,K,p,num_threads=1)[0]),[[v for v in EF if v>=K]]
    if e.startswith('pag'):
        import pag;o=pag.LoadOptions();o.index_path=f;o.metric=pag.Metric.L2;i=pag.Index();i.load(o)
        return (lambda q,p:np.asarray(i.search(q,K,p)[0]).astype('i8')),[[v for v in EF if v>=K]]
    if e.startswith(('ging','gv_')):
        import ginger;i=ginger.load(f);return (lambda q,p:i.search(q,K,p)[0]),[[v for v in EF if v>=K]]
    if e.startswith('svs'):
        import svs;i=svs.Vamana(f+'_c',svs.GraphLoader(f+'_g'),(svs.LeanVecLoader if 'lean' in e else svs.LVQLoader)(f+'_d'),svs.DistanceType.L2,num_threads=1)
        def g(q,p): i.search_window_size=p;return i.search(q,K)[0].astype('i8')
        return g,[[v for v in EF if v>=K]]
    if e.startswith('glass'):
        sys.path.insert(0,GLASS);import glass;qz=e.split('_')[2];glass.set_num_threads(4);xx=np.ascontiguousarray(x)
        G=glass.Index(index_type='HNSW',metric='L2',quant='SQ8U',R=int(e.split('_')[1]),L=200).build(xx);glass.set_num_threads(1);i=glass.Searcher(graph=G,data=xx,metric='L2',quantizer=qz,refine_quant='FP32');i.set_ef(64)
        if '@opt' in e:i.optimize(1)
        def g(q,p): i.set_ef(p);r=i.batch_search(q,K,1);return np.asarray(r[0] if isinstance(r,tuple) else r).reshape(len(q),-1)[:,:K].astype('i8')
        return g,[[v for v in EF if v>=K]]
    if e.startswith('pynn'):
        import pickle,numba;numba.set_num_threads(1);i=pickle.load(open(f,'rb'))
        def g(q,p): return i.query(q,k=K,epsilon=p[0],candidate_width=p[1],return_distances=False)
        o=g(qq:=np.load(DATA+ds+'_q.npy')[:50],(.1,max(20,K)))
        if isinstance(o,tuple): h=g;g=lambda q,p:h(q,p)[0]
        W=[w for w in geo(10,1.25,24) if w>=K];return g,[[(ep,w) for w in W] for ep in (0.,.05,.1,.2)]
    import faiss;faiss.omp_set_num_threads(1);i=faiss.read_index(f)
    if e[:3]=='fp_':
        def g(q,p): i.pipnn.search_L=p;return i.search(q,K)[1]
        return g,[[v for v in EF if v>=K]]
    if 'hnsw' in e:
        def g(q,p): i.hnsw.efSearch=p;return i.search(q,K)[1]
        return g,[[v for v in EF if v>=K]]
    b=faiss.downcast_index(i.base_index)
    def g(q,p): i.k_factor,b.nprobe=p;return i.search(q,K)[1]
    return g,[[(k,n) for n in geo(8,1.15,32)] for k in (3,4,5,6,7,10,15)]
def recall(x,q,gd,I):
    r=0
    for i,row in enumerate(np.asarray(I)):
        row=np.unique(row[row>=0]);r+=min(K,(((x[row]-q[i])**2).sum(1)<=gd[i,K-1]*(1+1e-5)+1e-6).sum())/K
    return r/len(I)
CFG='''distance_metric: SQUARED_L2
pipnn_config {{ num_passes: 2 max_degree: {deg} leader_selection {{ fanout_sequence: 10 fanout_sequence: 3 }} prune_config {{ alpha: {al} }} robust_prune_on_the_fly {{ }} }}
turbo_quant {{ extra_bits: {eb} allow_three_bit_prefix: true }}
''' + ('''pca {{ truncation {{ significance_threshold: 0.9 truncation_threshold: 0.5 alignment: 128 alignment_tail: 16 }} matrix_representation: MATRIX_REPRESENTATION_TURBOQUANT }}
''') + '''use_graph_compression: {comp}
reordering_algorithm: RECURSIVE_GRAPH_PARTITIONING
drop_dataset: true
'''
