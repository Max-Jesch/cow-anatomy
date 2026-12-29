"""Thin cover muscles, fascia-like sheets, laid over the finished deep layer. drape.py labels.npz outdir"""
import numpy as np,json,sys,os; sys.path.insert(0,'pipeline'); from vox import *; import scipy.ndimage as ndi
from matplotlib.path import Path as MP; from scipy.interpolate import splprep,splev
fn,out=sys.argv[1],sys.argv[2]; d=np.load(fn); H=float(d['h']); LO=d['lo']; lab=d['lab']; IC=d['IC']; SH=lab.shape
import glob
occ=(lab>0)|(IC>0)
for f in glob.glob('out/bones/*.npz'):
    q=np.load(f); v=q['v'].astype(float); a=np.maximum(((v.min(0)-LO)/H).astype(int)-2,0); b=np.minimum(((v.max(0)-LO)/H).astype(int)+3,SH)
    if (b>a).all(): occ[a[0]:b[0],a[1]:b[1],a[2]:b[2]]|=winding(v,q['f'],LO+a*H,H,tuple(int(x) for x in b-a))
q=np.load('out/trunk.npz'); occ|=winding(q['v'].astype(float),q['f'],LO,H,SH)
# hull: close the furrows between muscles so that a sheet spans them
r=int(.016/H); pad=r+2; o=np.pad(occ,pad); o[:,:pad]=o[:,pad:2*pad][:,::-1]; dil=EDT(~o)<=r; hull=~(EDT(dil)<=r)&dil; hull=ndi.binary_dilation(o,iterations=0) if False else (dil&(EDT(dil)>r)); hull=hull[pad:-pad,pad:-pad,pad:-pad]|occ
X=LO[0]+(np.arange(SH[0])+.5)*H; Y=LO[1]+(np.arange(SH[1])+.5)*H; Z=LO[2]+(np.arange(SH[2])+.5)*H; px=900-X/.001444; pz=1065-Z/.001444; A,B=np.meshgrid(px,pz,indexing='ij')
def poly(P,n=200,s=0.):
    P=np.array(P+[P[0]],float); t,_=splprep(P.T,s=s,per=True); return np.array(splev(np.linspace(0,1,n),t)).T
def sdf2(P): m=MP(poly(P)).contains_points(np.c_[A.ravel(),B.ravel()]).reshape(A.shape); return np.where(m,-EDT(m),EDT(~m))*H
SHEETS=[ # key, latin, en, de, group, polygon, thickness(mm) function of (px,py), kg target, fibre direction in side view (dx,dz)
('deltoideus_scap','M. deltoideus, pars scapularis','Deltoid, scapular part','Deltamuskel (Schulterblattteil)','shoulder',[(672,250),(720,262),(752,300),(740,370),(705,440),(672,500),(632,532),(614,528),(622,470),(642,390),(655,310)],lambda x,y:4+8*np.clip((y-330)/150,0,1),.45,(-.35,.94)),
('trapezius_cerv','M. trapezius, pars cervicalis','Trapezius, neck part','Kapuzenmuskel, Halsteil','neck_limb',[(392,170),(480,158),(580,146),(684,134),(694,175),(676,232),(650,295),(622,345),(604,340),(560,285),(490,228),(430,190)],lambda x,y:6.+0*x,.78,None),
('trapezius_thor','M. trapezius, pars thoracica','Trapezius, thoracic part','Kapuzenmuskel, Brustteil','neck_limb',[(694,134),(780,140),(880,150),(965,156),(905,184),(830,210),(750,226),(690,228),(682,205),(692,170)],lambda x,y:5.5+0*x,.62,None),
('cutaneus_trunci','M. cutaneus trunci','Cutaneous trunci (rose meat)','Hautmuskel, Rumpfteil','skin_muscle',[(812,300),(930,262),(1080,268),(1230,280),(1330,360),(1378,455),(1330,545),(1255,612),(1140,655),(1000,640),(880,590),(800,520),(792,410)],lambda x,y:4.+0*x,2.0,(.9,.43)),
('cutaneus_omobr','M. cutaneus omobrachialis','Cutaneous omobrachialis','Hautmuskel, Schulterteil','skin_muscle',[(650,250),(720,245),(772,300),(792,410),(780,500),(720,545),(650,530),(610,460),(618,350)],lambda x,y:3.+0*x,.55,(.1,1.))]
META=[]; os.makedirs(out,exist_ok=True); order=[0,1,2,4,3]; cur=hull
for k in order:
    key,la,en,de,gr,P,T,kg,fib=SHEETS[k]; s2=sdf2(P); th=T(A,B)/1000; dist=EDT(~cur).astype(np.float32)*H; side=(Y>.004)[None,:,None]
    edge=np.clip(-s2/.012,-.6,1)[:,None,:]; g=1.
    lat=np.zeros(SH,bool); 
    # only the outer face: nothing occupied further lateral in the same column, or dorsal rim
    lat=~(np.cumsum(cur[:,::-1],axis=1)[:,::-1]>0)
    zone=side&lat&(s2[:,None,:]<.004)
    tgt=kg/1.06/1000
    for it in range(12):
        f=th[:,None,:]*g*np.sqrt(np.clip(edge,0,1))-dist; m=zone&(f>0)&~cur; v=m.sum()*H**3; g*=np.clip(tgt/max(v,1e-9),.5,2)**.7
    F=np.where(zone&~cur,np.clip(f,-.004,.004),-.004).astype(np.float32); inner=cur&(ndi.binary_dilation(m,iterations=1)); F[inner]=np.minimum(.0006,.004); F=ndi.gaussian_filter(F,.8); idx=np.argwhere(m); a=np.maximum(idx.min(0)-4,0); b=np.minimum(idx.max(0)+5,SH); w=tuple(slice(x,y) for x,y in zip(a,b))
    vv,ff=mesh(np.pad(F[w],1,constant_values=-.004),LO+(a-1)*H,H,level=0.,smooth=8); np.savez_compressed(f'{out}/{key}.npz',v=vv.astype(np.float32),f=ff.astype(np.int32)); META.append(dict(key=key,latin=la,en=en,de=de,group=gr,kg=kg,src='e',layer=3,fib=fib)); print(key,'%.0f mL of %.0f, mean thickness factor %.2f'%(v*1e6,tgt*1e6,g))
    if gr!='skin_muscle' or key=='cutaneus_omobr': cur=cur|m
json.dump(META,open('out/drape_meta.json','w'),indent=0); np.savez_compressed('out/hull.npz',hull=cur,lo=LO,h=H)
