"""Apply explicit anatomical orientation fixes. Left limb frame: +X cranial, +Y lateral, +Z up. Saves out/ori/<bone>.npz"""
import numpy as np,sys,os,json
from scipy.spatial.transform import Rotation as Rn
OPS={ # bone:(source, ops)
'humerus_bub':('reg2/humerus_bub',[('ax',-90)]),'humerus_bos':('reg2/humerus_bos',[('ax',-90)]),
'radulna_bub':('reg2/radulna_bub',['mir']),'radulna_bos':('reg2/radulna_bos',['mir']),
'mc_bub':('reg2/mc_bub',['cond','flip']),'mc_bos':('reg2/mc_bos',['cond','flip']),
'mt_bub':('reg2/mt_bub',['cond']),'mt_bison':('reg2/mt_bison',['cond']),
'tibia_bub':('reg2/tibia_bub',[]),'tibia_bison':('reg2/tibia_bison',[]),
'p1_bub':('reg2/p1_bub',[('ax',180)]),'p2_bub':('reg2/p2_bub',[]),'p3_bub':('reg2/p3_bub',[('z',180)]),
'calcaneus_bub':('reg2/calcaneus_bub',[]),'centrotarsale_bub':('reg2/centrotarsale_bub',[]),'talus_bos':('reg/talus_bos',[]),
}
if os.path.exists('out/ops.json'):
    for k,v in json.load(open('out/ops.json')).items(): OPS[k]=(v[0],[tuple(o) if isinstance(o,list) else o for o in v[1]])
def longaxis(v):
    u=np.linalg.svd((v-v.mean(0))[::max(1,len(v)//20000)],full_matrices=False)[2][0]; return u if u[2]>0 else -u
def run(k):
    s,ops=OPS[k]; d=np.load(f'out/{s}.npz'); v,f=d['v'].astype(float),d['f']; c=v.mean(0)
    for o in ops:
        if o=='mir': v=v*[1,-1,1]; f=f[:,::-1]; c=v.mean(0)
        elif o=='flip': v=(v-c)@Rn.from_rotvec(longaxis(v)*np.pi).as_matrix().T+c
        elif o=='cond': # make distal condyle row mediolateral
            u=longaxis(v); h=(v-c)@u; w=v[h<np.quantile(h,0)+.07*np.ptp(h)]; w=w-w.mean(0); w=w-np.outer(w@u,u); a=np.linalg.svd(w[::max(1,len(w)//20000)],full_matrices=False)[2][0]; a=a if a[1]>0 else -a
            y=np.array([0,1,0.]); y=y-u*(y@u); y/=np.linalg.norm(y); ang=np.arctan2(np.cross(a,y)@u,a@y); v=(v-c)@Rn.from_rotvec(u*ang).as_matrix().T+c; print(k,'cond twist',round(np.degrees(ang),1))
        else:
            n,deg=o; ax={'ax':longaxis(v),'x':np.array([1,0,0.]),'y':np.array([0,1,0.]),'z':np.array([0,0,1.])}[n]; v=(v-c)@Rn.from_rotvec(ax*np.radians(deg)).as_matrix().T+c
    np.savez_compressed(f'out/ori/{k}.npz',v=v.astype(np.float32),f=f)
if __name__=='__main__':
    os.makedirs('out/ori',exist_ok=True)
    for k in (sys.argv[1:] or OPS): run(k)
