"""Split Bessie into connected components, move to canonical frame (X forward, Y left, Z up), report."""
import numpy as np,trimesh,json,os
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
d=np.load('out/bessie_raw.npz'); V=d['V']
C=np.c_[-V[:,0],V[:,2],V[:,1]+48.1934]
os.makedirs('out/bessie',exist_ok=True)
# weld identical positions so uv seams do not split parts
uq,inv=np.unique(np.round(C,5),axis=0,return_inverse=True); inv=inv.ravel()
rep=[]
for key in d.files:
    if key=='V': continue
    g,m=key.split('|'); F=inv[d[key]]; F=F[(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]
    n=len(uq); e=np.r_[F[:,:2],F[:,1:]]; _,lab=connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(n,n)),directed=False)
    fl=lab[F[:,0]]
    for k,l in enumerate(np.unique(fl)):
        f=F[fl==l]; u,fi=np.unique(f,return_inverse=True); v=uq[u]; fi=fi.reshape(-1,3)
        name=f'{g}__{m}__{k:03d}'; tm=trimesh.Trimesh(v,fi,process=False)
        np.savez_compressed(f'out/bessie/{name}.npz',v=v,f=fi)
        rep.append(dict(name=name,n=len(fi),lo=v.min(0).round(2).tolist(),hi=v.max(0).round(2).tolist(),c=v.mean(0).round(2).tolist(),wt=bool(tm.is_watertight),vol=float(abs(tm.volume))))
json.dump(rep,open('out/bessie_parts.json','w'))
import collections
print(collections.Counter(r['name'].rsplit('__',1)[0] for r in rep))
