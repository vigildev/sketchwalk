import numpy as np,json,gzip
P=np.load('xy.npy')[:,::-1].astype('f8');lo,hi=np.percentile(P,[.02,99.98],axis=0);c=(lo+hi)/2;s=(hi-lo).max()*1.03;N=lambda p:np.clip((p-c)/s+.5,0,1)
names={8:'Movies',10:'Music',17:'Animals',6:'Chemistry',30:'Stars and galaxies',21:'Ideas and everyday life',9:'French towns',16:'US counties',19:'Football players',15:'Ancient world',12:'US politics',1:'Video games',3:'German towns',2:'British towns',24:'India and Pakistan',18:'China and Southeast Asia',25:'Ice hockey',22:'Television',0:'World leaders',20:'Scholars and writers',14:'Scandinavia',11:'Spain and Latin America',33:'Japan',23:'Actors',29:'Medieval years',28:'Italy',31:'Australia and Canada',4:'Japanese players',7:'Midwest towns',26:'New England'}
from sklearn.cluster import KMeans
Q=np.load('xy.npy');k=KMeans(34,n_init=2,random_state=0).fit(Q[::4]);l=k.predict(Q);p=N(P)
A=[[names[c_],*[round(float(v),4) for v in np.median(p[l==c_],axis=0)]] for c_ in names];j=json.dumps(A).encode();j+=b' '*((-len(j)-4)%4)
b=np.uint32(len(j)).tobytes()+j+(p*65535).round().astype('<u2').tobytes();z=gzip.compress(b,9);open('../docs/data/map.bin.gz','wb').write(z);print(len(z),A[:3])
