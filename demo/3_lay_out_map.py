import numpy as np,time,umap
t=time.time();X=np.load('vec.npy');m=X.mean(0);w,V=np.linalg.eigh(np.cov((X[::5]-m).T));Y=((X-m)@V[:,::-1][:,:60]).astype('f4')
e=umap.UMAP(n_neighbors=20,min_dist=.05,metric='euclidean',n_epochs=200,n_jobs=4,low_memory=False).fit_transform(Y);np.save('xy.npy',e);print(time.time()-t)
