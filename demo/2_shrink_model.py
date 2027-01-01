import numpy as np
from safetensors.numpy import load_file
w=load_file('model/model.safetensors');P='' if 'embeddings.word_embeddings.weight' in w else 'bert.'
f=[];m=[]
def mat(n,bias=True):
    a=w[P+n+'.weight'].astype('f4');s=np.abs(a).max(1)/127;s[s==0]=1;f.append(s);m.append(np.rint(a/s[:,None]).astype('i1'))
    if bias:f.append(w[P+n+'.bias'])
def ln(n):f.append(w[P+n+'.weight']);f.append(w[P+n+'.bias'])
mat('embeddings.word_embeddings',0);mat('embeddings.position_embeddings',0);f.append(w[P+'embeddings.token_type_embeddings.weight'][0]);ln('embeddings.LayerNorm')
for l in range(6):
    L=f'encoder.layer.{l}.'
    for n in('query','key','value'):mat(L+'attention.self.'+n)
    mat(L+'attention.output.dense');ln(L+'attention.output.LayerNorm');mat(L+'intermediate.dense');mat(L+'output.dense');ln(L+'output.LayerNorm')
v=open('model/vocab.txt','rb').read().rstrip(b'\n')
open('model.bin','wb').write(b''.join(a.astype('f4').tobytes() for a in f)+b''.join(a.tobytes() for a in m)+v)
import os;print(os.path.getsize('model.bin'))
