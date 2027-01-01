"""Race engines at equal recall, one thread, taking turns, a different engine first each round. The kind of setting (for engines with two
knobs) is chosen on one half of the questions. On the other half the two neighbouring settings whose recall lies either side of the target
are found and timed, and speed is read off between them, never beyond them.
Usage: [K=10] [TS=.95,.99] python run.py DATASET ROUNDS sw ENGINE..."""
import sys,os,json;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));os.environ['PARLAY_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';from lib import *
ds,R=sys.argv[1],int(sys.argv[2]);x,q,gt,gd=data(ds);n=len(q)//2;A,B=slice(0,min(n,2000)),slice(n,n+min(n,3000));qa,ga,qb,gb=np.ascontiguousarray(q[A]),gd[A],np.ascontiguousarray(q[B]),gd[B]
E={e:load(ds,e,x) for e in sys.argv[3:]}
def sec(f,q,p):t=time.perf_counter();I=f(q,p);return time.perf_counter()-t,I
def bracket(f,l,T,q,g):                                     # neighbouring settings with recall below and at or above T
    a,b,ra,rb=-1,len(l)-1,0.,recall(x,q,g,f(q,l[-1]))
    if rb<T:return None
    while b-a>1:
        m=(a+b)//2;r=recall(x,q,g,f(q,l[m]))
        if r>=T:b,rb=m,r
        else:a,ra=m,r
    return (l[a],l[b],ra,rb) if a>=0 else (l[b],l[b],rb,rb)  # already above T at its quickest setting
for T in map(float,os.environ.get('TS','.95,.99').split(',')):
    S={}
    for e,(f,Ls) in E.items():
        ok=[(l,z) for l in Ls if (z:=bracket(f,l,T,qa,ga))]
        if ok:
            l=min(ok,key=lambda y:min(sec(f,qa,y[1][1])[0] for _ in range(3)))[0] if len(ok)>1 else ok[0][0];S[e]=bracket(f,l,T,qb,gb)
        if not S.get(e):S.pop(e,None);print(ds,T,e,'cannot reach',flush=True)
    N=list(S);Q={e:[] for e in N};out={}
    for r in range(R+1):
        for e in N[r%len(N):]+N[:r%len(N)]:
            f=E[e][0];lo,hi=S[e][:2];t=sec(f,qb,lo)[0],sec(f,qb,hi)[0]
            if r:Q[e].append(t)
    for e,(lo,hi,ra,rb) in S.items():
        w=0 if rb<=ra else (T-ra)/(rb-ra);t=np.array(Q[e]);ti=np.exp(np.log(t[:,0])*(1-w)+np.log(t[:,1])*w)/len(qb);out[e]=ti
        ref=out[N[0]];print(f'{ds} {T} {e:16} set={hi} rec={rb:.4f} (lo {ra:.4f}) qps@T={1/np.median(ti):8.0f} [{1/ti.max():.0f}-{1/ti.min():.0f}] ref_faster={np.median(ti/ref):.2f} [{(ti/ref).min():.2f}-{(ti/ref).max():.2f}]',flush=True)
