"""Trunk loft: surface through the rib centre lines, continued caudally as the peritoneal surface of the flank."""
import numpy as np,sys; sys.path.insert(0,'pipeline')
from geom import *; from scipy.interpolate import PchipInterpolator, CubicSpline
import skeleton_curves as SC
NU=90
def resample(p,n=NU):
    p=np.asarray(p,float); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]; s/=s[-1]; t=np.linspace(0,1,n); return np.c_[tuple(PchipInterpolator(s,p[:,i])(t) for i in range(3))]
BOT={1:(577,612),2:(600,634),3:(645,640),4:(692,643),5:(742,645),6:(792,648),7:(842,650),8:(900,655),9:(955,664),10:(1012,672),11:(1070,681),12:(1130,686),13:(1195,680)}
def rib_loop(i):
    r=SC.rib(i); c=SC.cart(i); pts=[np.array([r[0,0],0.0,r[0,2]-.004])]+[p for p in r[3::4]]
    if i<=8: pts+=[p for p in c[6::6]]
    else:
        k=8; pts+=[p for p in c[4:k:3]]; a=pts[-1]; b=P(*BOT[i],0); 
        # abdominal floor: bulging curve from the costal arch to the linea alba
        for t in (.3,.55,.78): pts.append(np.array([a[0]+(b[0]-a[0])*t,a[1]*np.cos(t*np.pi/2)**.62,a[2]+(b[2]-a[2])*np.sin(t*np.pi/2)**1.05]))
    pts.append(P(*BOT[i],0)); return resample(pts)
def flank(px0,pxb,pyb,ym,pym,roof=250):  # dorsal px, ventral midline px/py, max half width, its height
    top=[P(px0,roof,0),P(px0,roof+22,.045),P(px0,roof+20,.10),P(px0,roof+12,.145)]; m=(px0+pxb)/2; a=P(px0*.7+pxb*.3,pym,ym); b=P(pxb,pyb,0); q=[P(px0,roof+24,min(ym-.02,.20))] if ym>.17 else []; mid=[P(px0*.85+pxb*.15,(roof+30+pym)/2,ym*.97),a]
    low=[np.array([a[0]+(b[0]-a[0])*t,a[1]*np.cos(t*np.pi/2)**.6,a[2]+(b[2]-a[2])*np.sin(t*np.pi/2)**1.05]) for t in (.3,.55,.8)]; return resample(top+q+mid+low+[b])
ROWS=[rib_loop(i) for i in range(1,14)]+[flank(1245,1262,642,.258,430),flank(1315,1330,578,.226,400,252),flank(1385,1400,490,.172,375,262),flank(1450,1452,402,.128,350,282),flank(1500,1492,335,.100,310,292)]
RP=np.r_[np.arange(1,14),14,15,16,17,18].astype(float); G=np.array(ROWS); _cs=PchipInterpolator(RP,G,axis=0)
def loft(r): return _cs(r)
RR=np.linspace(1,18,360); SURF=_cs(RR)           # (360,NU,3)
from scipy.spatial import cKDTree
_t=cKDTree(SURF.reshape(-1,3)[:,[0,2]]); 
Tu=np.gradient(SURF,axis=1); Tr=np.gradient(SURF,axis=0); N=np.cross(Tr,Tu); N/=np.linalg.norm(N,axis=2)[:,:,None]+1e-12
if (N[...,1].mean()<0): N=-N
def R(px,py,o=0.):  # point on the lateral trunk surface at plate pixel, offset o mm outwards
    q=P(px,py); d,i=_t.query([[q[0],q[2]]],k=40); c=SURF.reshape(-1,3)[i[0]]; n=N.reshape(-1,3)[i[0]]; j=np.argmax(c[:,1]-30*d[0]); return c[j]+n[j]*o/1000
def closed_mesh():
    n,m=len(RR),NU; V=[SURF.reshape(-1,3)]; F=[]; i,j=np.meshgrid(np.arange(n-1),np.arange(m-1),indexing='ij'); a=(i*m+j).ravel(); b=a+1; c=a+m+1; d=a+m; F=np.r_[np.c_[a,b,c],np.c_[a,c,d]]
    S=SURF.reshape(-1,3); Vm=np.r_[S,S*[1,-1,1]]; F2=F[:,::-1]+len(S); caps=[]
    for r in (0,n-1):
        idx=np.r_[np.arange(m)+r*m,(np.arange(m)+r*m+len(S))[::-1]]; c=len(Vm); Vm=np.r_[Vm,Vm[idx].mean(0)[None]]; k=np.roll(idx,-1); t=np.c_[np.full(len(idx),c),idx,k]; caps.append(t if r else t[:,::-1])
    F=np.r_[F,F2,*caps]; v=Vm[F]; vol=np.einsum('ij,ij->i',v[:,0],np.cross(v[:,1],v[:,2])).sum()/6; return Vm,(F if vol>0 else F[:,::-1]),abs(vol)
if __name__=='__main__':
    V,F,vol=closed_mesh(); print('trunk volume L',vol*1000); np.savez('out/trunk.npz',v=V.astype(np.float32),f=F)
