"""Voxel union, repair and clean remesh of every bone. Writes out/bones/<name>.npz (left side / midline)."""
import numpy as np,json,os,sys,glob; sys.path.insert(0,'pipeline')
from vox import *; from scipy.spatial import cKDTree
from scipy.interpolate import RBFInterpolator
from concurrent.futures import ProcessPoolExecutor
M=json.load(open('out/skel_meta.json')); PARTS={}
for n in M: PARTS.setdefault(M[n].get('merge',n),[]).append(n)
def load(n): d=np.load(f'out/skel/{n}.npz'); return d['v'].astype(float),d['f']
def donor(kb,kd):
    """warp a complete donor bone (buffalo) onto the damaged Bos scan, in the scan frame, then carry it to the assembled pose"""
    a=np.load(f'out/{"ori" if kb!="femur_bos" else "reg2"}/{kb}.npz'); b=np.load(f'out/{"ori" if kd!="femur_bub" else "reg2"}/{kd}.npz'); va,vb,fb=a['v'].astype(float),b['v'].astype(float),b['f']; S=np.ptp(va,axis=0).max(); T=cKDTree(va[::3])
    # gentle low-order warp: affine first, then a stiff spline; damaged zones (large residual) are excluded so they cannot drag the donor in
    w=vb.copy(); rng=np.random.default_rng(0); A=va[::3]
    for it in range(12):
        i=rng.choice(len(w),4000,replace=False); d,j=T.query(w[i]); g=d<np.quantile(d,.75); X=np.linalg.lstsq(np.c_[w[i][g],np.ones(g.sum())],A[j[g]],rcond=None)[0]; w=.5*w+.5*(np.c_[w,np.ones(len(w))]@X)
    i=rng.choice(len(w),500,replace=False); d,j=T.query(w[i]); g=d<.012*S; q=(w[i][g]-w.mean(0))/S; w=w+RBFInterpolator(q,A[j[g]]-w[i][g],kernel='thin_plate_spline',smoothing=5e-2)((w-w.mean(0))/S)
    return va,w,fb
def affine(a,b): X=np.linalg.lstsq(np.c_[a,np.ones(len(a))],b,rcond=None)[0]; return lambda p:np.c_[p,np.ones(len(p))]@X
def go(n):
    ps=PARTS[n]; V=[load(p) for p in ps]; m=M[n]; allv=np.vstack([v for v,_ in V]); ext=np.ptp(allv,axis=0).max(); h=float(np.clip(ext/420,.00045,.0008)); 
    if n=='skull': h=.0009
    if n=='mandible': h=.0008
    extra=[]
    if n in ('femur','humerus'):
        va,w,fb=donor(n+'_bos',n+'_bub'); src=V[0][0]; T=affine(va,src); extra=[(T(w),fb)]; allv=np.vstack([allv,extra[0][0]])
    lo,sh=bounds(allv,h); occ=np.zeros(sh,bool)
    for v,f in V: occ|=winding(v,f,lo,h,sh)
    for v,f in extra:
        d=winding(v,f,lo,h,sh); d=ndi.binary_erosion(d,iterations=max(1,int(.0006/h))); occ|=d
    if n=='scapula':  # close the holes in the thin blade: fill missing pixels of the projected mid-surface
        yy=np.arange(sh[1]); cover=occ.any(1); full=ndi.binary_fill_holes(ndi.binary_closing(np.pad(cover,30),iterations=14))[30:-30,30:-30]; miss=ndi.binary_dilation(ndi.binary_fill_holes(cover)&~cover,iterations=2)
        a0=np.where(occ.any(1),occ.argmax(1),0).astype(float); a1=np.where(occ.any(1),sh[1]-1-occ[:,::-1].argmax(1),0).astype(float); good=ndi.binary_erosion(cover,iterations=3)&((a1-a0)*h<.02)
        ring=ndi.binary_dilation(miss,iterations=26)&~ndi.binary_dilation(miss,iterations=5)&good; R=np.argwhere(ring); R=R[np.random.default_rng(0).choice(len(R),min(1400,len(R)),replace=False)]; I=np.argwhere(ndi.binary_dilation(miss,iterations=5)&full)
        S0=[RBFInterpolator(R/100.,a[R[:,0],R[:,1]],kernel='thin_plate_spline',smoothing=.3,neighbors=120)(I/100.) for a in (a0,a1)]
        for (i,k),lo_,hi_ in zip(I,*S0):
            if hi_-lo_<3: hi_,lo_=(hi_+lo_)/2+1.5,(hi_+lo_)/2-1.5
            occ[i,int(round(lo_)):int(round(hi_))+1,k]=True
    if m['source'].startswith('Bos') or 'scan' in m['source']: occ=ndi.binary_closing(np.pad(occ,6),iterations=5 if n[0]=='L' else 2)[6:-6,6:-6,6:-6]
    # fill internal cavities so bones are solid (marrow is modelled separately)
    if n=='skull':   # stray scan spikes above the nasal bones
        qx=900-(lo[0]+(np.arange(sh[0])+.5)*h)/.001444; qz=1065-(lo[2]+(np.arange(sh[2])+.5)*h)/.001444; lim=np.interp(qx,[130,137,147,157,162],[326,316,302,293,284]); kill=(qz[None,:]<lim[:,None])&((qx>130)&(qx<162))[:,None]; occ&=~kill[:,None,:]
    if n not in ('skull','mandible'): occ=ndi.binary_fill_holes(occ)
    occ=keep_big(occ,.01 if n in('skull','mandible') else .05); sm=1.0 if 'scan' in m['source'] and len(ps)==1 else 1.6
    if n[0] in 'CT' and len(n)<4 and not n.startswith('Ca'): sm=1.5
    fld=ndi.gaussian_filter(occ.astype(np.float32),sm); tg={'skull':420000,'mandible':160000,'scapula':90000,'os_coxae':110000,'sacrum':90000,'femur':90000,'humerus':80000,'radius_ulna':80000,'tibia':60000}.get(n,50000 if ext>.12 else 24000)
    v,f=mesh(fld,lo,h,target=tg,smooth=14 if 'scan' in m['source'] else 25); np.savez_compressed(f'out/bones/{n}.npz',v=v.astype(np.float32),f=f.astype(np.int32)); return n,round(h*1000,2),len(f),round(occ.sum()*h**3*1e6,1)
if __name__=='__main__':
    os.makedirs('out/bones',exist_ok=True); ks=sys.argv[1:] or list(PARTS)
    if not sys.argv[1:]: [os.remove(x) for x in glob.glob('out/bones/*.npz')]
    vol={}
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(go,ks): vol[r[0]]=r[3]
    if not sys.argv[1:]:
        json.dump(vol,open('out/bone_vol.json','w')); mid=sum(v for k,v in vol.items() if M[k].get('sym') and M[k].get('tissue')!='cartilage'); lat=sum(v for k,v in vol.items() if not M[k].get('sym') and M[k].get('tissue')!='cartilage'); print(len(vol),'bones; volume litres midline %.1f, one side %.1f, total %.1f'%(mid/1000,lat/1000,(mid+2*lat)/1000))
