"""Volumetric muscle solver. muscles.py <h_mm> [iterations]"""
import numpy as np,json,sys,os,glob,time; sys.path.insert(0,'pipeline')
from numba import njit,prange; from scipy.spatial import cKDTree; from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator
from vox import *; import trunk as TR; from geom import P,K
import muscle_defs as MD
H=float(sys.argv[1])/1000 if len(sys.argv)>1 else .003; NIT=int(sys.argv[2]) if len(sys.argv)>2 else 24
LO=np.array([-1.19,-.012,0.]); SH=tuple(int(round(x/H)) for x in (2.40,.330,1.44)); GMAX=3.4
t0=time.time(); log=lambda *a:print('%5.0fs'%(time.time()-t0),*a,flush=True)
# ---- surfaces
def surf(m,ns=80,nt=28):
    rows=m['rows']; T=np.linspace(0,1,nt); G=[]
    for r in rows:
        r=np.array(r); 
        if len(r)==1: G.append(np.repeat(r,nt,0)); continue
        u=np.r_[0,np.cumsum(np.linalg.norm(np.diff(r,axis=0),axis=1))]; u/=u[-1]; G.append(np.c_[tuple(PchipInterpolator(u,r[:,i])(T) for i in range(3))])
    G=np.array(G); d=np.linalg.norm(np.diff(G.mean(1),axis=0),axis=1); u=np.r_[0,np.cumsum(d)]/d.sum(); s=np.linspace(0,1,ns); S=PchipInterpolator(u,G,axis=0)(s); th=PchipInterpolator(u,np.array(m['th'],float))(s)/1000
    e=m['edge']; pt=np.maximum(1-np.abs(2*T-1)**e,0)**(1/e); w=np.linalg.norm(S[:,-1]-S[:,0],axis=1); flat=np.clip(1-w/(2.2*th),0,1)[:,None]; pt=pt[None]*(1-flat)+flat   # narrow rows become round
    h=th[:,None]*np.maximum(pt,.22); F=np.gradient(S,axis=0); F/=np.linalg.norm(F,axis=2)[:,:,None]+1e-9
    return S,h,F
_NV=[]
ARCH={9:.60,10:.565,11:.53,12:.50,13:.47}
def loft_sheet(rr,uu,off,th,fib,cond=None):
    """rr,uu ranges on the trunk loft; off, th in mm (functions of r,u)"""
    r=np.linspace(*rr,260); u=np.linspace(*uu,130); iu=np.clip((u*(TR.NU-1)),0,TR.NU-1.001); i0=iu.astype(int); f=(iu-i0)[None,:,None]
    g=TR.loft(r); S=g[:,i0]*(1-f)+g[:,i0+1]*f; ir=np.clip((r-1)/17*(len(TR.RR)-1),0,len(TR.RR)-1).astype(int); N=TR.N[ir][:,i0]; Tu=TR.Tu[ir][:,i0]; Tr=TR.Tr[ir][:,i0]; Tu=Tu/np.linalg.norm(Tu,axis=2)[:,:,None]; Tr=Tr/np.linalg.norm(Tr,axis=2)[:,:,None]
    Rg,Ug=np.meshgrid(r,u,indexing='ij'); o=np.vectorize(off)(Rg,Ug) if callable(off) else np.full_like(Rg,off); t=np.vectorize(th)(Rg,Ug) if callable(th) else np.full_like(Rg,th,float); S=S+N*o[...,None]/1000; F=fib[0]*Tu+fib[1]*Tr; F/=np.linalg.norm(F,axis=2)[:,:,None]; k=np.ones_like(Rg,bool) if cond is None else np.vectorize(cond)(Rg,Ug); _NV.append(np.broadcast_to(N,S.shape)[k]); return S[k][None],np.maximum(t[k][None]/1000,.0008),F[k][None]
arch=lambda r:np.interp(r,list(ARCH),list(ARCH.values()))
def wall():
    W=[]; add=lambda k,l,e,d,kg,s,src='e':W.append((dict(Nv=_NV[-1],key=k,latin=l,en=e,de=d,group='trunk_wall',kg=kg,layer=1,src=src,tendon=(0,0)),s))
    add('transversus_abd','M. transversus abdominis','Transversus abdominis','Querer Bauchmuskel',1.6,loft_sheet((8.6,17.6),(.09,.93),3.2,3.4,(1,0),lambda r,u:r>13.0 or u>arch(r)+.015))
    add('obliquus_int','M. obliquus internus abdominis','Internal oblique (bavette)','Innerer schiefer Bauchmuskel',2.0,loft_sheet((11.6,17.8),(.13,.86),10.5,lambda r,u:5.8*np.clip((r-11.4)/3,.35,1)*np.clip((.92-u)/.2,.3,1),(.75,-.66),lambda r,u:r>13.25 or u>arch(r)+.02),'AHDB')
    add('obliquus_ext','M. obliquus externus abdominis','External oblique (flank)','Äußerer schiefer Bauchmuskel',2.9,loft_sheet((4.6,17.7),(.22,.90),lambda r,u:12.5+5.5*(lambda q:q*q*(3-2*q))(np.clip((r-11.5)/3,0,1))+2*np.clip((u-.5)/.2,0,1)*np.clip((13-r)/2,0,1),lambda r,u:4.6*np.clip((.95-u)/.15,.3,1),(.66,.75),lambda r,u:u>np.interp(r,[4.6,7,10,13,18],[.62,.52,.42,.30,.22])))
    add('rectus_abd','M. rectus abdominis','Rectus abdominis (flank steak)','Gerader Bauchmuskel',2.9,loft_sheet((3.6,17.8),(.80,.992),lambda r,u:9.5+2.5*(r<9),lambda r,u:9.5*np.clip((r-3)/3,.4,1)*np.clip((1.0-u)/.02,.4,1)*np.clip((u-.785)/.04,.35,1),(0,1)),'B91')
    add('rectus_thoracis','M. rectus thoracis','Rectus thoracis','Gerader Brustmuskel',.15,loft_sheet((1.2,4.4),(.62,.74),lambda r,u:11,3.6,(0,1)))
    return W
E_=[]
for m in MD.M:
    if m['key'] not in MD.DRAPED: E_.append((m,surf(m)))
E_+=wall(); NM=len(E_); KEYS=[e[0]['key'] for e in E_]; log(NM,'muscles')
# ---- static masks
def static():
    occ=np.zeros(SH,bool); 
    for f in sorted(glob.glob('out/bones/*.npz')):
        d=np.load(f); v,fc=d['v'].astype(float),d['f']; a=np.maximum(((v.min(0)-LO)/H).astype(int)-2,0); b=np.minimum(((v.max(0)-LO)/H).astype(int)+3,SH); 
        if (b<=a).any(): continue
        occ[a[0]:b[0],a[1]:b[1],a[2]:b[2]]|=winding(v,fc,LO+a*H,H,tuple(int(x) for x in b-a))
    d=np.load('out/trunk.npz'); inside=winding(d['v'].astype(float),d['f'],LO,H,SH); return occ,inside
bone,inside=static(); log('bones %.1f L, trunk %.1f L (half grid)'%(bone.sum()*H**3*1e3,inside.sum()*H**3*1e3))
# distance to the trunk surface (signed, negative inside)
dt=(EDT(~inside,sampling=H)-EDT(inside,sampling=H)).astype(np.float32)
X=LO[0]+(np.arange(SH[0])+.5)*H; Y=LO[1]+(np.arange(SH[1])+.5)*H; Z=LO[2]+(np.arange(SH[2])+.5)*H
# outline of the animal in side view (skin line minus skin and fat)
OUTL=np.array([(100,300),(180,170),(235,150),(300,160),(345,160),(445,160),(520,152),(600,142),(660,134),(700,132),(760,137),(820,146),(900,151),(1000,154),(1100,152),(1180,148),(1240,143),(1290,136),(1330,129),(1400,114),(1460,108),(1500,102),(1550,89),(1600,91),(1640,106),(1668,137),(1684,180),(1694,240),(1692,300),(1680,300),(1670,200),(1660,215),(1662,300),(1654,400),(1645,500),(1648,600),(1690,670),(1700,1000),(1500,1070),(1500,800),(1370,600),(1290,632),(1262,650),(1200,686),(1125,702),(1060,686),(1000,678),(900,670),(860,672),(800,690),(760,760),(760,1070),(560,1070),(600,730),(560,655),(500,600),(430,520),(360,450),(300,475),(130,492),(70,470)],float)
from matplotlib.path import Path as MP
pxg=TR.PX0-X/K if hasattr(TR,'PX0') else 900-X/K; pyg=1065-Z/K; A,B=np.meshgrid(pxg,pyg,indexing='ij'); poly=MP(OUTL).contains_points(np.c_[A.ravel(),B.ravel()]).reshape(A.shape)
from scipy.interpolate import RBFInterpolator
LW=np.array([(1290,190,25.5),(1350,250,26.5),(1400,170,17),(1450,160,17.5),(1480,120,8),(1540,120,9),(1500,230,22),(1545,262,24.6),(1600,215,19.5),(1640,215,13),(1400,350,26.8),(1480,350,25.8),(1560,350,24.4),(1640,350,18.4),(1420,460,25.6),(1500,460,25.8),(1580,470,24.2),(1630,480,20.5),(1460,540,24.6),(1540,560,24.2),(1600,600,22.4),(1340,150,17),(1560,650,23),(1300,300,28),(1250,250,23),
 (640,250,17),(700,250,20),(780,280,20.5),(560,470,22),(600,420,24),(660,400,25.5),(720,420,25.5),(770,470,24.5),(560,560,20),(640,520,25),(720,540,24.5),(780,560,21.5),(680,640,23.6),(740,650,22.6),(620,600,22),(900,300,26),(900,500,28),(1050,300,30),(1150,500,31),(1000,220,19),(1200,220,21),(1100,238,24.5),(1140,262,28),(1200,262,28),(1262,262,26),(1170,300,29.5),(1240,320,29.5),(640,170,10.5),(740,170,12),(850,180,12),(1000,175,11),(1150,170,12),(500,250,13),(400,250,13.2),(345,215,12.8),(440,200,11.5),(520,400,16),(420,380,11),(300,230,10),(300,330,11),(240,400,11),(150,420,8),(690,760,22),(1590,720,22.5)],float)
_w=RBFInterpolator(LW[:,:2]/200,LW[:,2]/100,kernel='linear',smoothing=.0)(np.c_[A.ravel(),B.ravel()]/200).reshape(A.shape); free=~bone&(Y>=0.0004)[None,:,None]
_din=EDT(poly,sampling=H); _dout=EDT(~poly,sampling=H); _sd=np.where(poly,-_din,_dout)
PEN=(np.maximum(0,(Y[None,:,None]-_w[:,None,:]+.004)/.012)**2+np.maximum(0,(_sd[:,None,:]+.003)/.009)**2).astype(np.float32); free&=PEN<1.2
# ---- phi fields
def frames(S,F):
    dsp=np.linalg.norm(np.gradient(S,axis=0),axis=2); T_=np.gradient(S,axis=1) if S.shape[1]>1 else np.zeros_like(S); T_=T_-(T_*F).sum(2,keepdims=True)*F; dt_=np.linalg.norm(T_,axis=2); bad=dt_<1e-6; T_=np.where(bad[...,None],np.cross(F,[0.3,.9,.3]),T_); T_/=np.linalg.norm(T_,axis=2,keepdims=True)+1e-12; return dsp,dt_,T_
TPZ=np.interp(900-X/K,[1062,1078,1117,1158,1198,1239,1281,1322,1336],[999,217,213,208,204,201.5,200.5,200,999]); _py=(1065-Z/K)[None,:]; above_tp=_py<TPZ[:,None]-4; below_tp=(_py>TPZ[:,None]-1)|(TPZ>900)[:,None]   # TPZ: underside of the transverse processes
def field(e,allowed):
    m,(S,h,F)=e
    if m['key'] in('longissimus','multifidus','spinalis'): allowed=allowed&above_tp[:,None,:]
    if m['key'] in('quadratus_lumborum','psoas_major','psoas_minor'): allowed=allowed&below_tp[:,None,:]
    p=S.reshape(-1,3); hh=h.reshape(-1); T=cKDTree(p)
    if S.shape[0]==1: dsp=np.full(len(p),.0095); dtt=np.full(len(p),.0095); Fv=F.reshape(-1,3); Tv=np.cross(m['Nv'],Fv); env=np.ones(len(p))
    else:
        a_,b_,Tv=frames(S,F); dsp=a_.reshape(-1); dtt=b_.reshape(-1); Tv=Tv.reshape(-1,3); Fv=F.reshape(-1,3); ss=np.linspace(0,1,S.shape[0]); env=np.repeat(np.clip(np.sin(np.pi*np.clip(ss,.0,1))*1.5,.12,1)**.8,S.shape[1])
    edge_s=np.zeros(S.shape[:2],bool); edge_t=np.zeros(S.shape[:2],bool)
    if S.shape[0]>1: edge_s[[0,-1]]=True; edge_t[:,[0,-1]]=True
    edge_s=edge_s.reshape(-1); edge_t=edge_t.reshape(-1); Nv=np.cross(Fv,Tv); hm=float((hh*(1+(GMAX-1)*env)).max())+.004
    a=np.maximum(((p.min(0)-hm-LO)/H).astype(int),0); b=np.minimum(((p.max(0)+hm-LO)/H).astype(int)+2,SH); c=4; g=[np.arange(a[i],b[i],c) for i in range(3)]; C=np.stack(np.meshgrid(*g,indexing='ij'),-1).reshape(-1,3); q=LO+(C+c/2)*H; d,_=T.query(q,workers=-1,distance_upper_bound=hm+H*c*.9); C=C[np.isfinite(d)]
    o=np.stack(np.meshgrid(*[np.arange(c)]*3,indexing='ij'),-1).reshape(-1,3); I=(C[:,None]+o[None]).reshape(-1,3); I=I[(I<np.array(SH)).all(1)]; I=I[allowed[I[:,0],I[:,1],I[:,2]]]; q=LO+(I+.5)*H; d,j=T.query(q,k=3,workers=-1,distance_upper_bound=hm)
    # smooth minimum over the 3 nearest samples in normalised distance
    j=np.minimum(j,len(p)-1); ok=np.isfinite(d[:,0]); I=I[ok]; j=j[ok]; d=d[ok]; q=q[ok]; best=np.full(len(I),99.,np.float32); jj=j[:,0].copy()
    for w in range(j.shape[1]):
        u=j[:,w]; x=q-p[u]; rn=(x*Nv[u]).sum(1); gr=1+np.abs(rn)/.018; rs=np.abs((x*Fv[u]).sum(1))-.55*dsp[u]*np.where(edge_s[u],1,gr); rt=np.abs((x*Tv[u]).sum(1))-.55*dtt[u]*np.where(edge_t[u],1,gr); v=np.sqrt(rn*rn+np.maximum(rs,0)**2+np.maximum(rt,0)**2)/hh[u]; v=np.where(np.isfinite(d[:,w]),v,99); b=v<best; best[b]=v[b]; jj[b]=u[b]
    en=env[jj]; k=best<1+(GMAX-1)*en; I=I[k]; return np.ravel_multi_index(I.T,SH).astype(np.int64),best[k].astype(np.float32),jj[k].astype(np.int32),en[k].astype(np.float32)
SUB={'psoas_major','psoas_minor','iliacus','quadratus_lumborum','obturator_int','levator_ani','coccygeus'}
# trunk wall stays locked: rib shell belongs to ribs and intercostal muscles
rib_half=.0066; Zc=Z[None,None,:]; shell=(np.abs(dt)<=rib_half); thorax=np.zeros(SH[0:1]+(SH[2],),bool)
# rib index of each lateral position decides where the intercostal shell is
tr=cKDTree(TR.SURF.reshape(-1,3)); 
idx=np.argwhere(shell&free); q=LO+(idx+.5)*H; _,j=tr.query(q,workers=-1); ri=TR.RR[j//TR.NU]; ui=(j%TR.NU)/(TR.NU-1)
ulo=np.interp(ri,[1,13],[.055,.06]); uhi=np.where(ri<=8,.955,np.interp(ri,[8,9,10,11,12,13],[.95,.60,.565,.53,.50,.47])); keep=(ri<=13)&(ui>ulo)&(ui<uhi); idx=idx[keep]; ri=ri[keep]; outer=dt[idx[:,0],idx[:,1],idx[:,2]]>-.0002
IC=np.zeros(SH,np.uint8); IC[idx[:,0],idx[:,1],idx[:,2]]=np.where(outer,1,2); log('intercostals %.2f L'%((IC>0).sum()*H**3*1e3))
allow_out=free&(dt>0)&(IC==0); allow_sub=free&(IC==0)&((dt>-.075)|(~inside))
@njit(cache=True)
def paint(ix,ph,en,c,lab,best,l,PN):
    for k in range(len(ix)):
        v=ph[k]/((1+(c-1)*en[k]) if c>1 else c)+PN[ix[k]]
        if v<best[ix[k]]: best[ix[k]]=v; lab[ix[k]]=l
@njit(cache=True)
def accumulate(ix,jj,lab,l,sx,sy,sz,cnt,n1,n2,ox,oy,oz,h):
    for k in range(len(ix)):
        i=ix[k]
        if lab[i]!=l: continue
        c=i%n2; r=i//n2; b=r%n1; a=r//n1; j=jj[k]; sx[j]+=ox+(a+.5)*h; sy[j]+=oy+(b+.5)*h; sz[j]+=oz+(c+.5)*h; cnt[j]+=1
from concurrent.futures import ThreadPoolExecutor
target=np.array([e[0]['kg']/1.06/1000 for e in E_]); N=SH[0]*SH[1]*SH[2]; NL=int(sys.argv[3]) if len(sys.argv)>3 and sys.argv[3].isdigit() else 0
cf='out/muscle_c.json'; sf='out/muscle_S.npz'; C0=json.load(open(cf)) if os.path.exists(cf) and '--fresh' not in sys.argv else {}
c=np.array([C0.get(k,1.6) for k in KEYS]); S0=[e[1][0].copy() for e in E_]
if '--fresh' not in sys.argv and os.path.exists(sf):
    z=np.load(sf)
    for i,k in enumerate(KEYS):
        if k in z.files and z[k].shape==E_[i][1][0].shape: E_[i]=(E_[i][0],(z[k].astype(float),E_[i][1][1],E_[i][1][2]))
hf='out/muscle_h.json'; HS={k:1. for k in KEYS}
if '--fresh' not in sys.argv and os.path.exists(hf): HS.update({k:v for k,v in json.load(open(hf)).items() if k in HS})
E_=[(m,(S,h*HS[m['key']],F)) for m,(S,h,F) in E_]
WALL={'transversus_abd','obliquus_int','obliquus_ext','rectus_abd','rectus_thoracis'}
PENf=PEN.ravel()
def solve(FL,c,nit,late=False):
    for it in range(nit):
        best=np.full(N,1.,np.float32); lab=np.zeros(N,np.uint8)
        for i,(ix,ph,_,en) in enumerate(FL): paint(ix,ph,en,c[i],lab,best,i+1,PENf)
        vol=np.bincount(lab,minlength=NM+1)[1:]*H**3; r=vol/target
        if it<nit-1: c=np.clip(c*np.clip(1/np.maximum(r,.05),.4,2.5)**(.42 if not late else .3),.4,GMAX)
    return lab,vol,r,c
def fields(): return [field(e,allow_sub if e[0]['key'] in SUB else allow_out) for e in E_]
for L in range(NL+1):
    FL=fields(); lab,vol,r,c=solve(FL,c,NIT if L==NL else (14 if L==0 else 7),L>0)
    log('round %d: median |err| %.1f%%, %d of %d within 10%%, %d below 70%%'%(L,np.median(abs(r-1))*100,(abs(r-1)<.1).sum(),NM,(r<.7).sum()))
    if L==NL: break
    for i,e in enumerate(E_):      # muscles stuck at the growth limit get a thicker profile, so they can push back
        k=e[0]['key']
        if k not in WALL and c[i]>=GMAX*.97 and r[i]<.95 and HS[k]<2.6 and L>=2: HS[k]*=1.14; E_[i]=(e[0],(e[1][0],e[1][1]*1.14,e[1][2]))
    for i,e in enumerate(E_):
        m,(S,h,F)=e; 
        if m['key'] in WALL: continue
        ns,nt=S.shape[:2]; n=ns*nt; ax=[np.zeros(n) for _ in range(4)]; accumulate(FL[i][0],FL[i][2],lab,i+1,*ax,SH[1],SH[2],*LO,H); cnt=ax[3].reshape(ns,nt)
        _,_,Tv_=frames(S,F); Nn=np.cross(F,Tv_); wd=np.linalg.norm(S[:,-1]-S[:,0],axis=1); nar=np.clip(1-wd/.03,0,1)[:,None,None]; sg=(ns*.05,nt*.16); w=ndi.gaussian_filter(cnt,sg,mode='nearest')+1e-6; mean=np.stack([ndi.gaussian_filter(ax[q].reshape(ns,nt),sg,mode='nearest')/w for q in range(3)],-1); Sb=np.stack([ndi.gaussian_filter(S[...,q]*cnt,sg,mode='nearest')/w for q in range(3)],-1); D_=mean-Sb
        s=np.linspace(0,1,ns); env=np.clip(np.sin(np.pi*s)*1.6,0,1)[:,None,None]; D_=D_*env*np.clip(w/ (np.median(w)*.15+1e-9),0,1)[...,None]
        _n=(D_*Nn).sum(2,keepdims=True)*Nn; _t=(D_*Tv_).sum(2,keepdims=True)*Tv_; _t=np.stack([ndi.gaussian_filter(_t[...,q],(5,7),mode='nearest') for q in range(3)],-1); D_=(_n+.6*_t)*(1-nar)+D_*nar; mag=np.linalg.norm(D_,axis=2,keepdims=True); D_*=np.minimum(1,.012/np.maximum(mag,1e-9)); S1=S+.65*D_
        # stay within reach of the anatomical course and keep the sheet smooth
        off=S1-S0[i]; mo=np.linalg.norm(off,axis=2,keepdims=True); lim=np.maximum(.030,1.1*h.max()) if h.max()>.008 else .018; S1=S0[i]+off*np.minimum(1,lim/np.maximum(mo,1e-9)); S1=np.stack([ndi.gaussian_filter(S1[...,q]-S0[i][...,q],(2.3,2.5),mode='nearest') for q in range(3)],-1)+S0[i]
        S1[...,1]=np.maximum(S1[...,1],.0025); F1=np.gradient(S1,axis=0); F1/=np.linalg.norm(F1,axis=2)[:,:,None]+1e-9; E_[i]=(m,(S1,h,F1))
json.dump({k:float(x) for k,x in zip(KEYS,c)},open(cf,'w')); json.dump(HS,open(hf,'w')); np.savez_compressed(sf,**{k:e[1][0].astype(np.float32) for k,e in zip(KEYS,E_)}); np.savez_compressed('out/muscle_F.npz',**{k:e[1][2].astype(np.float32) for k,e in zip(KEYS,E_)})
for k,x,y,z in sorted(zip(KEYS,vol*1e6,target*1e6,c),key=lambda t:t[1]/t[2]):
    if abs(x/y-1)>.15: print(f'   {k:22s} {x:6.0f} mL  target {y:6.0f}  {x/y:4.2f}  c={z:.2f}')
np.savez_compressed(f'out/labels_{int(H*1e4)}.npz',lab=lab.reshape(SH),IC=IC,lo=LO,h=H); json.dump([{k:v for k,v in e[0].items() if k not in('rows','Nv')} for e in E_],open('out/muscle_meta.json','w'),indent=0,default=float); log('labels saved, total %.1f kg per side'%(vol.sum()*1060))
out=sys.argv[sys.argv.index('--mesh')+1] if '--mesh' in sys.argv else None
if out:
    os.makedirs(out,exist_ok=True); [os.remove(f) for f in glob.glob(out+'/*.npz')]
    @njit(cache=True)
    def two(ix,ph,en,c,l,b1,l1,b2,PN):
        for k in range(len(ix)):
            i=ix[k]; v=ph[k]/((1+(c-1)*en[k]) if c>1 else c)+PN[i]
            if v<b1[i]: b2[i]=b1[i]; b1[i]=v; l1[i]=l
            elif v<b2[i]: b2[i]=v
    b1=np.full(N,1.,np.float32); b2=np.full(N,1.,np.float32); l1=np.zeros(N,np.uint8)
    for i,(ix,ph,_,en) in enumerate(FL): two(ix,ph,en,c[i],i+1,b1,l1,b2,PENf)
    blocked=~free.ravel()
    def one(i):
        ix,ph,jj,en=FL[i]; I=np.array(np.unravel_index(ix,SH)); own=l1[ix]==i+1
        if own.sum()<50: return
        a=np.maximum(I[:,own].min(1)-4,0); b=np.minimum(I[:,own].max(1)+5,SH); w=np.all((I>=a[:,None])&(I<b[:,None]),0); J=(I[:,w]-a[:,None]); v=ph[w]/np.where(c[i]>1,1+(c[i]-1)*en[w],c[i])+PENf[ix[w]]; f=np.full(tuple(b-a),-.35,np.float32); o=np.where(l1[ix[w]]==i+1,b2[ix[w]],b1[ix[w]]); f[J[0],J[1],J[2]]=np.clip(o-v,-.35,.35)
        lc,nl=ndi.label(f>0); 
        if nl>1: q=np.bincount(lc.ravel()); q[0]=0; f[(q<.10*q.max())[lc]&(lc>0)]=-.05
        f=ndi.gaussian_filter(np.pad(f,2,constant_values=-.35),.85); vv,ff=mesh(f,LO+(a-2)*H,H,level=0.004,smooth=6)
        if len(ff): np.savez_compressed(f"{out}/{KEYS[i]}.npz",v=vv.astype(np.float32),f=ff.astype(np.int32))
    with ThreadPoolExecutor(8) as ex: list(ex.map(one,range(NM)))
    for k,n in ((1,'intercostales_ext'),(2,'intercostales_int')):
        g=np.where(k==1,np.minimum(dt-.0002,.0066-dt),np.minimum(-.0002-dt,.0066+dt)); g=np.where(IC==k,np.maximum(g,.0003),np.where(IC>0,g,-.0015)).astype(np.float32); g=ndi.gaussian_filter(g,.8); vv,ff=mesh(np.pad(g,1,constant_values=-.0015),LO-H,H,level=0.,smooth=8); np.savez_compressed(f'{out}/{n}.npz',v=vv.astype(np.float32),f=ff.astype(np.int32))
    log(len(glob.glob(out+'/*.npz')),'meshes')
