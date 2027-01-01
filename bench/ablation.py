"""What the step-length correction is worth. First make a copy of the engine that can switch it off:
  mkdir ../ablation && cp -r ../sketchwalk ../build.sh ../ablation && (cd ../ablation && patch -p1 < ../bench/ablation.patch && sh build.sh)
Usage: python ablation.py oai 0,256      (0 means the default sketch)"""
import os,sys,numpy as np,time,json
sys.path.insert(0,'../ablation');import sketchwalk
D='data';ds=sys.argv[1];x=np.load(f'{D}/{ds}_b.npy');q=np.load(f'{D}/{ds}_q.npy');H=len(q)//2;gd=np.load(f'{D}/{ds}_gd.npy')[H:][:3000,9];qt=np.ascontiguousarray(q[H:][:3000])
def rec(I): return np.mean([(((x[r[r>=0]]-qt[i])**2).sum(1)<=gd[i]*(1+1e-5)+1e-6).sum()/10 for i,r in enumerate(np.asarray(I))])
E={}
for sk in map(int,sys.argv[2].split(',')):
  for d in (0,1):
    if d: os.environ['DROP']='1'
    else: os.environ.pop('DROP',None)
    E[(sk,'dropped' if d else 'corrected')]=sketchwalk.Index(x,sketch=sk or None);print('built',sk,d,E[(sk,'dropped' if d else 'corrected')]._core.sketch,flush=True)
G=[.01*1.09**i for i in range(60)];out={}
for T in (.95,.99):
  S={}
  for n,e in E.items():
    a,b=-1,len(G)-1
    while b-a>1:
      m=(a+b)//2
      if rec(e.search(qt,10,slack=G[m])[0])>=T:b=m
      else:a=m
    S[n]=G[b]
  Q={n:[] for n in E}
  for _ in range(7):
    for n in E: t=time.perf_counter();E[n].search(qt,10,slack=S[n]);Q[n].append(3000/(time.perf_counter()-t))
  for n in E: out[f'{T}|{n[0]}|{n[1]}']=[int(np.median(Q[n])),round(S[n],4),round(float(rec(E[n].search(qt,10,slack=S[n])[0])),4)];print(ds,T,n,out[f'{T}|{n[0]}|{n[1]}'],flush=True)
json.dump(out,open(f'results/{ds}_ablation.json','w'),indent=1)
