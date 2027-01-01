import json,numpy as np,gzip,os,re
T=json.load(open('t.json'));B=json.load(open('b.json'));X=np.load('vec.npy');n=len(X)
bad=[i for i in range(n) if not T[i]]
for i in bad:
    m=re.match(r'Title:\s*(.*?)\s*Content:\s*(.*)',B[i],re.S)
    if m:T[i],B[i]=m[1],m[2]
print('untitled',sum(not t for t in T))
m=X[::11].mean(0);R=np.linalg.qr(np.random.default_rng(2).normal(size=(384,384)))[0].astype('f4');Y=(X-m)@R.T;nY=(Y**2).sum(1);base=X@m
N=(n+31)//32*32;s1=Y>0;f1=nY/np.abs(Y).sum(1)
blk=np.zeros((N//32,1920),'u1');ids=np.arange(N,dtype='u4');a=np.full(N,1e38,'f4');b=np.zeros(N,'f4');a[:n]=-base;b[:n]=-f1
blk[:,:128]=ids.reshape(-1,32).view('u1');blk[:,128:256]=a.reshape(-1,32).view('u1');blk[:,256:384]=b.reshape(-1,32).view('u1')
nib=np.zeros((N,96),'u1');nib[:n]=(s1.reshape(n,96,4)*np.array([1,2,4,8],'u1')).sum(2);nb=nib.reshape(-1,32,96)
blk[:,384:]=(nb[:,:16]|nb[:,16:]<<4).transpose(0,2,1).reshape(-1,1536)
head=np.zeros(64,'u1');head[:4]=np.array([n],'i4').view('u1')
sk=head.tobytes()+m.astype('f4').tobytes()+R.astype('f4').tobytes()+blk.tobytes()
C=np.clip(np.floor(Y/(Y.std(1,keepdims=True)*.335)),-8,7).astype('i4');C=np.where(s1,np.maximum(C,0),np.minimum(C,-1));f4=nY/((C+.5)*Y).sum(1);v=(C&7).astype('u1')
pl=np.zeros((n,152),'u1');pl[:,:4]=f4.astype('f4').reshape(-1,1).view('u1');pl[:,4:8]=base.astype('f4').reshape(-1,1).view('u1')
for p in range(3):pl[:,8+48*p:56+48*p]=np.packbits(v>>p&1,axis=1,bitorder='little')
def w(p,d):
    z=gzip.compress(d,9);open('../docs/data/'+p,'wb').write(z);print(p,len(d)/1e6,len(z)/1e6)
open('sk.bin','wb').write(sk);open('pl.bin','wb').write(pl.tobytes())
w('sketches.bin.gz',sk);w('model.bin.gz',open('model.bin','rb').read());w('titles.txt.gz','\n'.join(t.replace('\n',' ') for t in T).encode())
def snip(s):
    s=re.sub(r'(?i)\b(thumb(nail)?|right|left|\d+px|frame)\|','',s);s=re.sub(r'\b\d+px ','',s);s=re.sub(r'Category:.*','',s,flags=re.S);s=re.sub(r'=+ [^=]{1,60} =+',' ',s);s=re.sub(r'\s+',' ',s).strip();return s if len(s)<230 else s[:230].rsplit(' ',1)[0]+'…'
tot=0
os.makedirs('../docs/data/text',exist_ok=True)
for c in range(0,n,2048):z=gzip.compress('\n'.join(snip(s) for s in B[c:c+2048]).encode(),9);tot+=len(z);open(f'../docs/data/text/{c//2048}.gz','wb').write(z)
print('text',tot/1e6)
P=pl.tobytes();h=len(P)//152//2*152
w('sharpen-0.bin.gz',P[:h]);w('sharpen-1.bin.gz',P[h:])
