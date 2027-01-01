import gzip,json,numpy as np,time,re
t=time.time();V=np.empty((230000,384),'f4');T=[];B=[];n=0
for l in gzip.open('wiki_minilm.ndjson.gz','rb'):
    i=l.index(b'"all-MiniLM-L6-v2":[')+20
    V[n]=np.array(l[i:l.index(b']',i)].split(b','),'f4');o=json.loads(l[:i-20].rstrip(b', ')+b'}');b=o['body'];m=re.match(r'Title: (.*?) Content: (.*)',b,re.S);T.append(m[1] if m else '');B.append(m[2] if m else b);n+=1
np.save('vec.npy',V[:n]);json.dump(T,open('t.json','w'));json.dump(B,open('b.json','w'));print(n,time.time()-t,sum(map(len,B))/n,T[:5],sum(t=='' for t in T),np.linalg.norm(V[:3],axis=1))
