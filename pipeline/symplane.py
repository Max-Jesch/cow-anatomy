"""Find mirror plane of near-symmetric bones; output centred mesh with plane = XZ (normal Y)."""
import numpy as np,trimesh,sys,os,glob
from scipy.spatial import cKDTree
from scipy.optimize import minimize
import fast_simplification as fs
from concurrent.futures import ProcessPoolExecutor
S='sources/'; L={'c1_deer':S+'objaverse/wtd_c1.glb','c2_deer':S+'objaverse/wtd_c2.glb','c3_deer':S+'objaverse/wtd_c3.glb','c4_deer':S+'objaverse/wtd_c4.glb','c5_deer':S+'objaverse/wtd_c5.glb','c67':S+'objaverse/vertebrae_kh.glb','t_deer':S+'objaverse/wtd_t.glb','t_deer2':S+'objaverse/deer_thoracic_m.glb',
'l_bos':S+'objaverse/cow_vertebra_unknown.glb','l_deer':S+'objaverse/deer_lumbar_m.glb','l1_deer':S+'objaverse/wtd_l1.glb','sac_deer':S+'objaverse/deer_sacrum_m.glb','sac_wtd':S+'objaverse/wtd_sacrum.glb','c1_deer2':S+'objaverse/deer_atlas_m.glb','c2_deer2':S+'objaverse/deer_axis_m.glb','c2_sheep':S+'objaverse/sheep_vertebrae.glb',
'talus_deer':S+'zenodo/deer_astragalus.glb','p2_bub':S+'zenodo/ii_phalanx_l.glb','p3_bub':S+'zenodo/iii_phalanx_l.glb'}
def clean(f,keep=300000):
    m=trimesh.load(f,force='mesh',process=False); v=np.asarray(m.vertices,float); s=np.ptp(v,axis=0).max(); v=(v-v.mean(0))/s
    uq,inv=np.unique(np.round(v,6),axis=0,return_inverse=True); F=inv.ravel()[np.asarray(m.faces)]; F=F[(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]; m=trimesh.Trimesh(uq,F,process=False)
    cc=trimesh.graph.connected_components(m.face_adjacency,nodes=np.arange(len(F)),min_len=1); F=F[max(cc,key=len)]
    m=trimesh.Trimesh(uq,F,process=False); m.remove_unreferenced_vertices(); v,F=np.asarray(m.vertices),np.asarray(m.faces)
    if len(F)>keep: v,F=fs.simplify(v.astype(np.float32),F.astype(np.int64),target_count=keep); v=np.asarray(v,float)
    return v*s,F
def go(k):
    v,f=clean(L[k]); m=trimesh.Trimesh(v,f,process=False); np.random.seed(0); p=trimesh.sample.sample_surface(m,4000,seed=1)[0]; s=np.ptp(p,axis=0).max(); c=p.mean(0); q=(p-c)/s; T=cKDTree(q)
    def cost(x):
        n=x[:3]/np.linalg.norm(x[:3]); r=q-2*np.outer(q@n-x[3],n); d=T.query(r)[0]; return np.minimum(d,.06).mean()
    g=[]; N=200; i=np.arange(N)+.5; ph=np.arccos(1-i/N); th=np.pi*(1+5**.5)*i
    for n in np.c_[np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)]: g.append((cost(np.r_[n,0]),*n))
    g.sort(); best=min((minimize(cost,np.r_[x[1:],0],method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-6,maxiter=600)) for x in g[:6]),key=lambda r:r.fun)
    n=best.x[:3]/np.linalg.norm(best.x[:3]); c=c+n*best.x[3]*s
    w=(v-c); w0=w-np.outer(w@n,n); a=np.linalg.svd(w0[::max(1,len(w0)//20000)],full_matrices=False)[2][0]; b=np.cross(a,n)
    B=np.array([a,n,b]); 
    if np.linalg.det(B)<0: B[2]*=-1
    np.savez_compressed(f'out/sym/{k}.npz',v=(w@B.T).astype(np.float32),f=f.astype(np.int32)); return k,round(best.fun*100,2),round(float(s),3)
if __name__=='__main__':
    os.makedirs('out/sym',exist_ok=True)
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(go,sys.argv[1:] or L): print(*r)
