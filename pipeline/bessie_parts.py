"""Split the Google Body cow into connected parts and list them."""
import numpy as np,trimesh,json,sys
P='sources/googlebody/cow_anatomy/Bessie.obj'
V=[];groups={};g=mat=None
for l in open(P,errors='ignore'):
    if l.startswith('v '): V.append([float(x) for x in l.split()[1:4]])
    elif l.startswith('g '): g=l.split()[1]
    elif l.startswith('usemtl'): mat=l.split()[1]
    elif l.startswith('f '):
        idx=[int(t.split('/')[0])-1 for t in l.split()[1:]]
        for k in range(1,len(idx)-1): groups.setdefault((g,mat),[]).append((idx[0],idx[k],idx[k+1]))
V=np.array(V); print('bbox',V.min(0),V.max(0))
np.savez_compressed('out/bessie_raw.npz',V=V,**{f'{a}|{b}':np.array(f) for (a,b),f in groups.items()})
for k,f in sorted(groups.items()): 
    f=np.array(f); v=V[np.unique(f)]; print(k,len(f),v.min(0).round(1),v.max(0).round(1))
