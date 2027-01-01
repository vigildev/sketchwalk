import scann,numpy as np,time,sys,os
D='data/';ds,leaves,ah=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);soar=len(sys.argv)>4
x=np.load(D+ds+'_b.npy');q=np.load(D+ds+'_q.npy')[:1000];gd=np.load(D+ds+'_gd.npy')[:1000,9];d=x.shape[1]
m=x[::7].mean(0);X=x-m;Y=q-m
if ds=='oai':
    Q=np.linalg.qr(np.random.default_rng(0).normal(size=(d,d)))[0].astype('f4')
    for i in range(0,len(X),20000):X[i:i+20000]=X[i:i+20000]@Q
    Y=np.ascontiguousarray(Y@Q)
del x
t=time.time();b=scann.scann_ops_pybind.builder(X,10,'squared_l2');kw=dict(soar_lambda=1.5,overretrieve_factor=2.) if soar else {}
s=b.tree(num_leaves=leaves,num_leaves_to_search=50,training_sample_size=100000,**kw).score_ah(ah,anisotropic_quantization_threshold=.2).reorder(100);s.set_n_training_threads(4);ix=s.build();print(ds,'leaves',leaves,'ah',ah,'soar',soar,'build',round(time.time()-t),flush=True)
p=f'data/sc_{ds}_{leaves}_{ah}_{int(soar)}';os.makedirs(p,exist_ok=True);ix.serialize(p)
rec=lambda I:np.mean([(((X[r]-y)**2).sum(1)<=g*(1+1e-5)+1e-6).sum()/10 for r,y,g in zip(I,Y,gd)])
run=lambda l,r:ix.search_batched(Y,final_num_neighbors=10,leaves_to_search=l,pre_reorder_num_neighbors=r)[0]
for T in(.95,.99):
    best=(0,)
    for r in(20,30,50,80,130,200):
        l=4
        while l<leaves/2 and rec(run(l,r))<T-.002:l=max(l+1,int(l*1.15))
        if l>=leaves/2:continue
        dt=9
        for _ in range(3):t=time.perf_counter();run(l,r);dt=min(dt,time.perf_counter()-t)
        best=max(best,(1000/dt,l,r))
    print(T,best,flush=True)
