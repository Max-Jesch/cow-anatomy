import numpy as np
from numba import njit,prange
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
import fast_simplification as fs
@njit(cache=True)
def _wind(v,f,n0,n1,n2,out):
    # v in voxel coords; rays along axis 2 through (i+.5,j+.5) columns, out[i,j,k] accumulates signed crossings (int16)
    for t in range(f.shape[0]):
        ax,ay,az=v[f[t,0]]; bx,by,bz=v[f[t,1]]; cx,cy,cz=v[f[t,2]]
        A=(bx-ax)*(cy-ay)-(cx-ax)*(by-ay)
        if A==0: continue
        i0=max(0,int(np.ceil(min(ax,bx,cx)-.5))); i1=min(n0-1,int(np.floor(max(ax,bx,cx)-.5))); j0=max(0,int(np.ceil(min(ay,by,cy)-.5))); j1=min(n1-1,int(np.floor(max(ay,by,cy)-.5)))
        for i in range(i0,i1+1):
            x=i+.5000013
            for j in range(j0,j1+1):
                y=j+.5000007
                w0=((bx-x)*(cy-y)-(cx-x)*(by-y))/A; w1=((cx-x)*(ay-y)-(ax-x)*(cy-y))/A; w2=1-w0-w1
                if w0<0 or w1<0 or w2<0: continue
                z=w0*az+w1*bz+w2*cz; k=int(np.ceil(z-.5)); k=max(0,k)
                if k<n2: out[i,j,k]+= (-1 if A>0 else 1)
@njit(cache=True,parallel=True)
def _cum(a):
    for i in prange(a.shape[0]):
        for j in range(a.shape[1]):
            s=0
            for k in range(a.shape[2]): s+=a[i,j,k]; a[i,j,k]=s
def winding(v,f,lo,h,shape,axes=(2,0,1)):
    """boolean interior by signed scanline winding, majority over 3 axes. voxel centre = lo+(i+.5)h"""
    p=(np.asarray(v,np.float64)-lo)/h; f=np.asarray(f,np.int64); votes=np.zeros(shape,np.int8)
    for a in axes:
        o=[x for x in (0,1,2) if x!=a]+[a]; q=p[:,o]; sg=1 if o in ([0,1,2],[1,2,0],[2,0,1]) else -1
        g=f if sg>0 else f[:,::-1]; b=np.zeros([shape[x] for x in o],np.int16); _wind(q,g,b.shape[0],b.shape[1],b.shape[2],b); _cum(b); votes+=np.transpose(b>0,np.argsort(o)).astype(np.int8)
    return votes*2>len(axes)
def bounds(v,h,pad=6):
    lo=v.min(0)-pad*h; n=np.ceil((v.max(0)+pad*h-lo)/h).astype(int); return lo,tuple(int(x) for x in n)
def mesh(field,lo,h,level=.5,target=None,agg=4,smooth=8):
    if field.max()<=level: return np.zeros((0,3)),np.zeros((0,3),int)
    v,f,_,_=marching_cubes(field,level); v=v.astype(np.float32); f=f[:,::-1].astype(np.int64)
    if smooth: v=taubin(v,f,smooth).astype(np.float32)
    if target and len(f)>target*1.1: v,f=fs.simplify(v,f,target_count=int(target),agg=agg)
    return (v+.5)*h+lo,f
def keep_big(mask,frac=.02):
    l,n=ndi.label(mask); 
    if n<=1: return mask
    c=np.bincount(l.ravel()); c[0]=0; return (c>=frac*c.max())[l]

from scipy.sparse import coo_matrix
def taubin(v,f,n=10,lam=.5,mu=-.53):
    if len(v)==0: return v
    e=np.r_[f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]; e=np.r_[e,e[:,::-1]]; N=len(v); A=coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(N,N)).tocsr(); A.data[:]=1; d=np.asarray(A.sum(1)).ravel(); d[d==0]=1; x=np.asarray(v,np.float64)
    for _ in range(n):
        for k in (lam,mu): x=x+k*(A@x/d[:,None]-x)
    return x
import edt as _edt
def EDT(m,sampling=1.):
    m=np.ascontiguousarray(np.asarray(m,np.uint8)); a=(float(sampling),)*m.ndim if np.isscalar(sampling) else tuple(sampling)
    return _edt.edt(m,anisotropy=a,parallel=14,black_border=False)
