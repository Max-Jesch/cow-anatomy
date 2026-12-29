"""Thin-plate warp of Google Body soft parts from its skeleton to ours, driven by corresponding bone landmarks."""
import numpy as np,json,os,sys,glob; sys.path.insert(0,'pipeline')
from geom import *; from scipy.interpolate import RBFInterpolator
B=lambda i,g='bone':np.load(f'out/bessie/Skeletal__{g}__{i:03d}.npz')['v'].astype(float)
O=lambda n:np.load(f'out/bones/{n}.npz')['v'].astype(float)
J={k:np.array(v) for k,v in json.load(open('out/joints.json')).items()}; H={k:np.array(v) for k,v in json.load(open('out/head_lm.json')).items()}
A=[];T=[];W=[]
def pair(a,t,sym=True):
    a=np.asarray(a,float);t=np.asarray(t,float); A.append(a);T.append(t)
    if sym and abs(a[1])>.5: A.append(a*[1,-1,1]);T.append(t*[1,-1,1])
def ends(v,q=.03,ax=None):
    c=v.mean(0); u=np.linalg.svd(v-c,full_matrices=False)[2][0] if ax is None else np.array(ax,float); u=u if (u[2]>0 or (abs(u[2])<.2 and u[0]>0)) else -u; h=(v-c)@u; return v[h>=np.quantile(h,1-q)].mean(0),v[h<=np.quantile(h,q)].mean(0)
# vertebrae: ventral body + spine tip
Vb={'C2':194,'C3':193,'C4':192,'C5':191,'C6':190,'C7':189,'T1':188,'T2':178,'T3':164,'T4':144,'T5':134,'T6':128,'T7':124,'T8':122,'T9':118,'T10':116,'T11':112,'T13':108,'L1':106,'L2':102,'L3':98,'L4':94,'L5':92,'L6':90}
for n,i in Vb.items():
    a=B(i); o=O(n); z=lambda v:(v[v[:,2]>np.quantile(v[:,2],.985)].mean(0),v[v[:,2]<np.quantile(v[:,2],.03)].mean(0))
    for p,q in zip(z(a),z(o)): pair([p[0],0,p[2]],[q[0],0,q[2]],False)
a=B(195);o=O('C1'); pair([a[:,0].mean(),0,a[:,2].mean()],[o[:,0].mean(),0,o[:,2].mean()],False); 
for v in ('max','min'): pair([a[:,0].mean(),getattr(a[:,1],v)(),a[:,2].mean()],[o[:,0].mean(),getattr(o[:,1],v)(),o[:,2].mean()],False)
rb={1:184,2:180,3:174,4:154,5:137,6:130,7:126,8:120,9:114,10:110,11:104,13:96}
for r,i in rb.items():
    a=B(i); a=a[a[:,1]>0]; o=O(f'rib{r}'); 
    for q in (.02,.35,.65,.985):
        za,zo=np.quantile(a[:,2],q),np.quantile(o[:,2],q); s=lambda v,z0:v[abs(v[:,2]-z0)<.02*np.ptp(v[:,2])+1e-9].mean(0); pair(s(a,za),s(o,zo))
p,q=ends(B(142)); po,qo=ends(O('scapula')); pair(p,po); pair(q,qo)
p,q=ends(B(148),ax=(.8,0,.6)); po,qo=ends(O('humerus'),ax=(.8,0,.6)); pair(p,po); pair(q,qo)
p,q=ends(B(136)); po,qo=ends(O('radius_ulna')); pair(p,po); pair(q,qo)
p,q=ends(B(152)); po,qo=ends(O('metacarpus')); pair(p,po); pair(q,qo)
a=np.r_[B(172),B(168)]; o=np.r_[O('fore_P3_lat'),O('fore_P3_med')]; pair([a[:,0].max(),a[:,1].mean(),0],[o[:,0].max()+.012,o[:,1].mean(),0]); pair([a[:,0].min(),a[:,1].mean(),0],[o[:,0].min()-.03,o[:,1].mean(),0])
p,q=ends(B(84)); po,qo=ends(O('femur')); pair(p,po); pair(q,qo)
p,q=ends(B(60)); po,qo=ends(O('tibia')); pair(p,po); pair(q,qo)
p,q=ends(B(54)); po,qo=ends(O('metatarsus')); pair(p,po); pair(q,qo); p,q=ends(B(50)); po,qo=ends(O('calcaneus')); pair(p,po)
a=np.r_[B(76),B(80)] if 0 else np.r_[B(76),B(72)]; o=np.r_[O('hind_P3_lat'),O('hind_P3_med')]; a=np.r_[B(80),B(76)]; pair([a[:,0].max(),a[:,1].mean(),0],[o[:,0].max()+.012,o[:,1].mean(),0]); pair([a[:,0].min(),a[:,1].mean(),0],[o[:,0].min()-.03,o[:,1].mean(),0])
pv=B(48); pv=pv[pv[:,1]>0]; o=O('os_coxae'); 
for f in (lambda v:v[v[:,0]>np.quantile(v[:,0],.985)].mean(0),lambda v:v[v[:,0]<np.quantile(v[:,0],.015)].mean(0),lambda v:v[v[:,2]>np.quantile(v[:,2],.985)].mean(0)): pair(f(pv),f(o))
a=pv[pv[:,1]<1.2]; b=o[o[:,1]<.012]; pair([a[:,0].max(),0,a[:,2].min()],[b[:,0].max(),0,b[:,2].min()],False); pair([a[:,0].min(),0,a[:,2].min()+1],[b[:,0].min(),0,b[:,2].min()+.02],False)
a=B(86); o=O('sacrum'); p,q=ends(a,ax=(1,0,-.35)); po,qo=ends(o,ax=(1,0,-.35)); pair([p[0],0,p[2]],[po[0],0,po[2]],False); pair([q[0],0,q[2]],[qo[0],0,qo[2]],False)
# tail
tb=sorted([B(i) for i in (82,74,62,46,44,42,40,38,36,34,26,22,18,16,14,11,8,5,3,0,1,2,7,10,13,20,24,28,32,30)],key=lambda v:-v[:,2].mean()-0*v[:,0].mean()); tc=np.array([v.mean(0) for v in tb]); tc=tc[np.argsort(tc[:,0]-0*tc[:,2])[::-1]]; 
order=[np.array([-62,0,87.])]; 
A.append(np.array([-62.,0,87]));T.append(O('Ca1').mean(0)); A.append(np.array([-68.,0,87]));T.append(O('Ca3').mean(0)); A.append(np.array([-74.,0,86]));T.append(O('Ca5').mean(0)); A.append(np.array([-77.,0,80]));T.append(O('Ca7').mean(0)); A.append(np.array([-78.,0,70]));T.append(O('Ca10').mean(0)); A.append(np.array([-79.,0,52]));T.append(O('Ca18').mean(0))
# sternum
for bi,on in ((186,'sternebra1'),(182,'sternebra2'),(175,'sternebra3'),(159,'sternebra4'),(139,'sternebra5'),(132,'sternebra6')):
    a=B(bi);o=O(on); pair([a[:,0].mean(),0,a[:,2].min()],[o[:,0].mean(),0,o[:,2].min()],False)
# head
from scipy.spatial import cKDTree
sk=np.r_[B(1,'skull'),B(0,'skull')]; info=json.load(open('out/reg/info.json')); vs=np.load('out/reg/skull_bos.npz')['v'].astype(float)  # scan placed in reference pose
o=O('skull'); full=np.load('out/skel/skull.npz')['v'].astype(float); idx=np.random.default_rng(2).choice(len(vs),4000,replace=False); d,_=cKDTree(sk).query(vs[idx]); idx=idx[d<.45]; idx=idx[np.random.default_rng(3).permutation(len(idx))[:60]]
for i in idx: A.append(vs[i]); T.append(full[i])
A=np.array(A);T=np.array(T); s=.0155; print(len(A),'landmark pairs')
W=RBFInterpolator(A*s,T,kernel='thin_plate_spline',smoothing=2e-5); r=np.linalg.norm(W(A*s)-T,axis=1)*1000; print('residual mm: median %.1f, 95%% %.1f, max %.1f'%(np.median(r),np.quantile(r,.95),r.max()))
os.makedirs('out/gb',exist_ok=True)
for f in glob.glob('out/bessie/*.npz'):
    n=os.path.basename(f)[:-4]
    if n.startswith('Skeletal__bone') or n.startswith('Skeletal__skull') or n.startswith('Skeletal__Cart'): continue
    d=np.load(f); np.savez_compressed(f'out/gb/{n}.npz',v=W(d['v'].astype(float)*s).astype(np.float32),f=d['f'].astype(np.int32))
