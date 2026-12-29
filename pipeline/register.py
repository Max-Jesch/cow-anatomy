"""Register bone scans to the reference skeleton (orientation, side, uniform scale). Saves cleaned full-res scans in the reference frame."""
import numpy as np,trimesh,json,os,sys,glob
from scipy.spatial import cKDTree
import fast_simplification as fs
from concurrent.futures import ProcessPoolExecutor
S='sources/'; B=lambda *ids:[f'out/bessie/Skeletal__bone__{i:03d}.npz' for i in ids]
SK=lambda i:[f'out/bessie/Skeletal__skull__{i:03d}.npz']
P={ # name:(scan file, reference parts, half)
'scapula_bub':(S+'zenodo/scapula_l.glb',B(142),0),'humerus_bos':(S+'objaverse/cow_bone_raw.glb',B(148),0),'humerus_bub':(S+'zenodo/humerus_l.glb',B(148),0),
'radulna_bos':(S+'objaverse/F3_cow.glb',B(136),0),'radulna_bub':(S+'zenodo/radius_ulna_l.glb',B(136),0),
'mc_bos':(S+'zenodo/bos_metacarpus1.glb',B(152),0),'mc_bos2':(S+'zenodo/bos_metacarpus2.glb',B(152),0),'mc_bub':(S+'zenodo/metacarpi_l.glb',B(152),0),
'pelvis_bub':(S+'zenodo/pelvis_l.glb',B(48),1),'femur_bos':(S+'smithsonian/185df298/*.obj',B(84),0),'femur_bos2':(S+'smithsonian/12559c1d/*.obj',B(84),0),'femur_bub':(S+'zenodo/femur_l.glb',B(84),0),
'tibia_bub':(S+'zenodo/tibia_l.glb',B(60),0),'tibia_bison':(S+'smithsonian/2ac389f3/*.obj',B(60),0),'calcaneus_bub':(S+'zenodo/calcaneus.glb',B(50),0),'centrotarsale_bub':(S+'zenodo/centrotarsale.glb',B(52),0),
'mt_bub':(S+'zenodo/metatarsi_l.glb',B(54),0),'mt_bison':(S+'smithsonian/70a0f74e/*.obj',B(54),0),'talus_bos':(S+'zenodo/astragalo_de_bos_taurus_-_virtarmed.glb',B(50),0),
'p1_bub':(S+'zenodo/i_phalanx_l.glb',B(162),0),'p2_bub':(S+'zenodo/ii_phalanx_l.glb',B(170),0),'p3_bub':(S+'zenodo/iii_phalanx_l.glb',B(172),0),
'skull_bos':(S+'openforest/skull.stl',SK(1),0),'jaw_bos':(S+'openforest/jaw.stl',SK(0),0),
'c1_deer':(S+'objaverse/wtd_c1.glb',B(195),0),'c2_deer':(S+'objaverse/wtd_c2.glb',B(194),0),'c3_deer':(S+'objaverse/wtd_c3.glb',B(193),0),'c4_deer':(S+'objaverse/wtd_c4.glb',B(192),0),'c5_deer':(S+'objaverse/wtd_c5.glb',B(191),0),
'c6x':(S+'objaverse/vertebrae_kh.glb',B(190),0),'c7x':(S+'objaverse/vertebrae_kh.glb',B(189),0),'t_deer':(S+'objaverse/wtd_t.glb',B(144),2),'l_bos':(S+'objaverse/cow_vertebra_unknown.glb',B(94),0),'l_deer':(S+'objaverse/deer_lumbar_m.glb',B(94),0),
'sacrum_deer':(S+'objaverse/deer_sacrum_m.glb',B(86),0),'sacrum_horse':(S+'objaverse/horse_sacrum.glb',B(86),0)}
def ref(parts,half):
    V=[];F=[];n=0
    for p in parts:
        d=np.load(p); v,f=d['v'],d['f']
        if half==1: k=(v[f][:,:,1].mean(1)>-.05); f=f[k]
        V.append(v);F.append(f+n);n+=len(v)
        if half==2: V.append(v*[1,-1,1]);F.append(f[:,::-1]+n);n+=len(v)
    m=trimesh.Trimesh(np.vstack(V),np.vstack(F),process=False); m.remove_unreferenced_vertices(); return m
def umeyama(a,b):
    ma,mb=a.mean(0),b.mean(0); A,Bm=a-ma,b-mb; U,D,Vt=np.linalg.svd(Bm.T@A/len(a)); s=np.ones(3)
    if np.linalg.det(U@Vt)<0: s[2]=-1
    R=U@np.diag(s)@Vt; c=(D*s).sum()/(A**2).sum()*len(a); return c,R,mb-c*R@ma
def go(k):
    try:
        f,parts,half=P[k]; f=glob.glob(f)[0]; m=trimesh.load(f,force='mesh',process=False); v=np.asarray(m.vertices,float); fc=np.asarray(m.faces)
        uq,inv=np.unique(np.round(v/np.ptp(v,axis=0).max(),6),axis=0,return_inverse=True); first=np.zeros(len(uq),int); first[inv.ravel()]=np.arange(len(v)); v=v[first]; fc=inv.ravel()[fc]
        fc=fc[(fc[:,0]!=fc[:,1])&(fc[:,1]!=fc[:,2])&(fc[:,0]!=fc[:,2])]; m=trimesh.Trimesh(v,fc,process=False)
        cc=trimesh.graph.connected_components(m.face_adjacency,nodes=np.arange(len(fc)),min_len=1); 
        if k not in('skull_bos','jaw_bos'): fc=fc[max(cc,key=len)]
        else: fc=fc[np.concatenate([c for c in cc if len(c)>2000])]
        m=trimesh.Trimesh(v,fc,process=False); m.remove_unreferenced_vertices()
        r=ref(parts,half); rng=np.random.default_rng(0); np.random.seed(0)
        a=trimesh.sample.sample_surface(m,5000,seed=1)[0]; b=trimesh.sample.sample_surface(r,5000,seed=1)[0]; tb=cKDTree(b)
        ca,cb=a.mean(0),b.mean(0); Ea=np.linalg.svd(a-ca,full_matrices=False)[2]; Eb=np.linalg.svd(b-cb,full_matrices=False)[2]
        sc=np.sqrt(((b-cb)**2).sum(1).mean()/((a-ca)**2).sum(1).mean()); res=[]
        import itertools
        for sg in itertools.product((1,-1),repeat=3):
            for perm in ((0,1,2),(0,2,1),(1,0,2)):
                M=Eb.T@(np.diag(sg)@Ea[list(perm)]); mir=np.linalg.det(M)<0
                X=np.diag([1,1,-1.]) if mir else np.eye(3); a0=a@X; Rt=M@X; T=(sc,Rt,cb-sc*Rt@(ca@X))
                sub=a0[::5]
                for it in range(45):
                    q=T[0]*sub@T[1].T+T[2]; d,i=tb.query(q); g=d<=np.quantile(d,.85); T=umeyama(sub[g],b[i[g]])
                q=T[0]*a0@T[1].T+T[2]; e=(tb.query(q)[0].mean()+cKDTree(q).query(b)[0].mean())/2
                res.append((e,mir,T,X))
        res.sort(key=lambda t:t[0]); bn=[x for x in res if not x[1]][0]; bm=[x for x in res if x[1]][0]
        size=np.ptp(b,axis=0).max(); e,mir,T,X=res[0]
        V=T[0]*np.asarray(m.vertices)@X@T[1].T+T[2]; F=np.asarray(m.faces); F=F[:,::-1] if mir else F
        nf=len(F)
        if nf>400000: V,F=fs.simplify(V.astype(np.float32),F.astype(np.int64),target_count=400000)
        mm=trimesh.Trimesh(V,F,process=False)
        if mm.volume<0: F=F[:,::-1]
        np.savez_compressed(f'out/reg/{k}.npz',v=np.asarray(V,np.float32),f=np.asarray(F,np.int32))
        return k,nf,round(bn[0]/size*100,2),round(bm[0]/size*100,2),float(T[0]),bool(mir)
    except Exception as ex: import traceback; return k,'ERR',traceback.format_exc()[-300:]
if __name__=='__main__':
    os.makedirs('out/reg',exist_ok=True); ks=sys.argv[1:] or list(P); info={}
    with ProcessPoolExecutor(7) as ex:
        for r in ex.map(go,ks): print(r,flush=True); info[r[0]]=r[1:]
    old=json.load(open('out/reg/info.json')) if os.path.exists('out/reg/info.json') else {}; old.update(info); json.dump(old,open('out/reg/info.json','w'))
