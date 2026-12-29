import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.spatial.transform import Rotation as Rn
K=0.001444; PX0=900; PY0=1065
def P(px,py,y=0.): return np.array([(PX0-px)*K,y,(PY0-py)*K])   # plate pixel -> metres (X cranial, Y left, Z up)
def unit(v): return np.asarray(v,float)/np.linalg.norm(v)
def frame(d,yref=(0,1,0)):  # long axis d (points distally), y = mediolateral reference
    d=unit(d); y=np.asarray(yref,float); y=unit(y-d*(y@d)); x=np.cross(y,-d); return np.array([x,y,-d]).T   # columns: cranial, lateral, proximal
def place(v,A,B,TA,direction,scale,yref=(0,1,0),srcy=(0,1,0),aniso=(1,1)):
    """rotate bone so A->B points along direction, scale, anchor A at TA. aniso scales (cranio-caudal, medio-lateral)"""
    A,B=np.asarray(A,float),np.asarray(B,float); F0=frame(B-A,srcy); F1=frame(direction,yref); w=(v-A)@F0; w=w*[aniso[0],aniso[1],1]*scale; M=lambda q:((np.asarray(q,float)-A)@F0*[aniso[0],aniso[1],1]*scale)@F1.T+TA
    return w@F1.T+TA, M
def curve(pts,n=60):
    pts=np.asarray(pts,float); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]; s/=s[-1]; t=np.linspace(0,1,n); return np.c_[tuple(PchipInterpolator(s,pts[:,i])(t) for i in range(3))]
def sweep(c,wid,thk,wdir,n=20,power=2.6,cap=True):
    """sweep a superellipse along curve c (n,3); wid/thk half sizes; wdir (n,3) direction of the wide axis"""
    c=np.asarray(c); T=np.gradient(c,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]; W=wdir-(wdir*T).sum(1)[:,None]*T; W/=np.linalg.norm(W,axis=1)[:,None]; N=np.cross(T,W)
    a=np.linspace(0,2*np.pi,n,endpoint=False); ca,sa=np.cos(a),np.sin(a); e=2/power; u=np.sign(ca)*abs(ca)**e; w=np.sign(sa)*abs(sa)**e
    V=c[:,None]+W[:,None]*(u[None,:,None]*np.asarray(wid)[:,None,None])+N[:,None]*(w[None,:,None]*np.asarray(thk)[:,None,None]); m=len(c); V=V.reshape(-1,3); F=[]
    i=np.arange(m-1)[:,None]*n; j=np.arange(n)[None]; k=(j+1)%n; q=np.stack([i+j,i+k,i+n+k,i+n+j],-1).reshape(-1,4); F=np.r_[q[:,[0,1,2]],q[:,[0,2,3]]]
    if cap: b=len(V); V=np.r_[V,c[:1],c[-1:]]; jj=np.arange(n); kk=(jj+1)%n; F=np.r_[F,np.c_[np.full(n,b),kk,jj],np.c_[np.full(n,b+1),(m-1)*n+jj,(m-1)*n+kk]]
    # orientation fix
    v0,v1,v2=V[F[:,0]],V[F[:,1]],V[F[:,2]]; vol=(np.einsum('ij,ij->i',v0,np.cross(v1,v2))).sum()
    return V,(F if vol>0 else F[:,::-1])
