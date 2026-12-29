"""Pass 2: buffalo (labelled left) -> reference without mirroring; Bos/bison scans -> buffalo scan (side resolved scan-to-scan)."""
import numpy as np,trimesh,json,sys,itertools
from scipy.spatial import cKDTree
import register as G
from register import P,umeyama
from concurrent.futures import ProcessPoolExecutor
def pts(m,n,s): return trimesh.sample.sample_surface(m,n,seed=s)[0]
def fit(a,b,mir_ok,n0=45):
    tb=cKDTree(b); ca,cb=a.mean(0),b.mean(0); Ea=np.linalg.svd(a-ca,full_matrices=False)[2]; Eb=np.linalg.svd(b-cb,full_matrices=False)[2]
    sc=np.sqrt(((b-cb)**2).sum(1).mean()/((a-ca)**2).sum(1).mean()); res=[]
    # denser rotations about the long axis as well
    for sg in itertools.product((1,-1),repeat=3):
        for th in np.deg2rad([0,45,90,135]):
            Rl=np.array([[1,0,0],[0,np.cos(th),-np.sin(th)],[0,np.sin(th),np.cos(th)]])
            M=Eb.T@(Rl@np.diag(sg)@Ea); mir=np.linalg.det(M)<0
            if mir and not mir_ok: continue
            X=np.diag([1,1,-1.]) if mir else np.eye(3); a0=a@X; Rt=M@X; T=(sc,Rt,cb-sc*Rt@(ca@X)); sub=a0[::6]
            for it in range(n0):
                q=T[0]*sub@T[1].T+T[2]; d,i=tb.query(q); g=d<=np.quantile(d,.85); T=umeyama(sub[g],b[i[g]])
            q=T[0]*a0@T[1].T+T[2]; res.append(((tb.query(q)[0].mean()+cKDTree(q).query(b)[0].mean())/2,mir,T,X))
    res.sort(key=lambda t:t[0]); return res
def load(k): d=np.load(f'out/reg/{k}.npz'); return trimesh.Trimesh(d['v'],d['f'],process=False)
def apply(m,r):
    e,mir,T,X=r; V=T[0]*np.asarray(m.vertices)@X@T[1].T+T[2]; F=np.asarray(m.faces); return V,(F[:,::-1] if mir else F)
def job(t):
    k,tgt=t
    m=load(k); info=json.load(open('out/reg/info.json'))[k]
    # undo a previous mirror so that "left" labels hold
    if tgt is None:
        if info[4]: m=trimesh.Trimesh(m.vertices*[1,-1,1],m.faces[:,::-1],process=False)
        b=pts(G.ref(*P[k][1:]),6000,1); mo=False
    else:
        d=np.load(f'out/reg2/{tgt}.npz'); b=pts(trimesh.Trimesh(d['v'],d['f'],process=False),6000,1); mo=True
    a=pts(m,6000,2); r=fit(a,b,mo); size=np.ptp(b,axis=0).max(); V,F=apply(m,r[0])
    np.savez_compressed(f'out/reg2/{k}.npz',v=V.astype(np.float32),f=F.astype(np.int32))
    o=[x for x in r if x[1]!=r[0][1]]
    return k,tgt,'best %.2f%%'%(r[0][0]/size*100),'mir' if r[0][1] else 'same','other-hand %.2f%%'%(o[0][0]/size*100) if o else ''
if __name__=='__main__':
    import os; os.makedirs('out/reg2',exist_ok=True)
    A=[(k,None) for k in ('scapula_bub','humerus_bub','radulna_bub','mc_bub','pelvis_bub','femur_bub','tibia_bub','mt_bub','calcaneus_bub','centrotarsale_bub','p1_bub','p2_bub','p3_bub')]
    Bb=[('humerus_bos','humerus_bub'),('radulna_bos','radulna_bub'),('mc_bos','mc_bub'),('mc_bos2','mc_bub'),('femur_bos','femur_bub'),('femur_bos2','femur_bub'),('tibia_bison','tibia_bub'),('mt_bison','mt_bub')]
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(job,A): print(*r)
        for r in ex.map(job,Bb): print(*r)
