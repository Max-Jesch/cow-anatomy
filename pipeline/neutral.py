"""Vertebrae in neutral pose: X cranial, Y left, Z dorsal, canal roughly horizontal, unit max size=1, symmetrised from the better half."""
import numpy as np,trimesh,sys,cv2; sys.path.insert(0,'pipeline')
import manifold3d as mf, fast_simplification as fs
from preview import shade
N={'c1':('c1_deer2',1,156,1),'c2':('c2_deer2',1,198,1),'c3':('c3_deer',0,0,1),'c4':('c4_deer',1,0,1),'c5':('c5_deer',1,0,-1),'c67':('c67',1,318,-1),'ta':('t_deer',1,228,1),'tb':('t_deer2',1,66,1),'l':('l_bos',0,72,-1),'l_d':('l_deer',1,42,1),'sac':('sac_deer',1,204,1)}
def sym(v,f,side):
    # cut at y=0, keep side, mirror (triangle clip through trimesh slice, watertightness not needed later: we voxelise)
    m=trimesh.Trimesh(v,f,process=False); h=trimesh.intersections.slice_mesh_plane(m,[0,side,0],[0,0,0]); V,F=np.asarray(h.vertices),np.asarray(h.faces)
    return np.r_[V,V*[1,-1,1]],np.r_[F,F[:,::-1]+len(V)]
if __name__=='__main__':
    im=[]
    for k,(s,y,t,side) in N.items():
        d=np.load(f'out/sym/{s}.npz'); v=d['v'].astype(float); v=v*[-1,-1,1] if y else v; c,sn=np.cos(np.radians(t)),np.sin(np.radians(t)); v=v@np.array([[c,0,sn],[0,1,0],[-sn,0,c]]).T
        v/=np.ptp(v,axis=0).max(); v,f=sym(v,d['f'],side); v-=[(v[:,0].min()+v[:,0].max())/2,0,v[:,2].min()]
        np.savez_compressed(f'out/sym/n_{k}.npz',v=v.astype(np.float32),f=f.astype(np.int32))
        q=fs.simplify(v.astype(np.float32),f.astype(np.int64),target_count=60000) if len(f)>70000 else (v,f); m=trimesh.Trimesh(*q,process=False)
        S=560; fit=(np.array([-.55,-.05,-9]),np.array([.55,1.05,9])); row=[]
        for R,lab in ((np.array([[-1,0,0],[0,0,1],[0,1,0.]]),'x'),(np.array([[0,1,0],[0,0,1],[1,0,0.]]),'y')):
            a=shade(m,R,S,fit=fit); sc=(S-12)/1.1
            for g in np.arange(-.5,.51,.1):
                X=int(S/2+g*sc); cv2.line(a,(X,0),(X,S),(210,170,120),1); cv2.putText(a,f'{(-g if lab=="x" else g):.1f}',(X+1,S-4),0,.34,(0,0,200),1)
            for g in np.arange(0,1.01,.1):
                Y=int(S/2-(g-.5)*sc); cv2.line(a,(0,Y),(S,Y),(210,170,120),1); cv2.putText(a,f'{g:.1f}',(1,Y-1),0,.34,(0,0,200),1)
            cv2.putText(a,k+(' lateral' if lab=='x' else ' front'),(30,14),0,.45,(0,0,0),1); row.append(a)
        im.append(np.hstack(row))
    while len(im)%2: im.append(np.full_like(im[0],255))
    A=[np.hstack(im[i:i+2]) for i in range(0,len(im),2)]; cv2.imwrite('refs/n1.png',np.vstack(A[:3])); cv2.imwrite('refs/n2.png',np.vstack(A[3:]))
