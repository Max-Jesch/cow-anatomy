"""Fast orthographic previews of meshes with numpy z-buffer (no GPU needed). usage: preview.py out.png mesh [mesh..]"""
import sys,numpy as np,trimesh,cv2
def shade(m,R,size=420,col=(225,215,195),fit=None):
    v=m.vertices@R.T; f=m.faces
    lo,hi=(v.min(0),v.max(0)) if fit is None else fit
    s=(size-12)/max((hi-lo)[:2]); c=(lo+hi)/2
    p=np.c_[(v[:,0]-c[0])*s+size/2,-(v[:,1]-c[1])*s+size/2]
    n=m.face_normals@R.T; keep=n[:,2]>0; f=f[keep]; n=n[keep]
    o=np.argsort(v[f].mean(1)[:,2]); im=np.full((size,size,3),255,np.uint8)
    L=np.array([.4,.5,.77]); sh=np.clip(n@L,0,1)*.8+.2
    P=np.round(p[f]*16).astype(np.int32)
    for i in o: cv2.fillConvexPoly(im,P[i],tuple(int(c*sh[i]) for c in col),shift=4)
    return im
VIEWS={'front':np.eye(3),'side':np.array([[0,0,-1],[0,1,0],[1,0,0.]]),'top':np.array([[1,0,0],[0,0,-1],[0,1,0.]]),'back':np.diag([-1,1,-1.])}
if __name__=='__main__':
    rows=[]
    for p in sys.argv[2:]:
        m=trimesh.load(p,force='mesh',process=False)
        if len(m.faces)>120000:
            import fast_simplification as fs
            v,f=fs.simplify(np.asarray(m.vertices,np.float32),np.asarray(m.faces,np.int64),target_count=80000); m=trimesh.Trimesh(v,f,process=False)
        # principal axis frame, long axis up
        v=m.vertices-m.vertices.mean(0); _,_,Vt=np.linalg.svd(v[::max(1,len(v)//20000)],full_matrices=False)
        if np.linalg.det(Vt)<0: Vt[2]*=-1
        B=np.array([Vt[1],Vt[0],-Vt[2]]); B=B if np.linalg.det(B)>0 else np.array([Vt[1],Vt[0],Vt[2]])
        m2=trimesh.Trimesh(v@B.T,m.faces,process=False)
        row=np.hstack([shade(m2,VIEWS[k]) for k in VIEWS]); ext=np.ptp(m2.vertices,axis=0)
        cv2.putText(row,f"{p.split('/')[-2][:30]} f={len(m.faces)} ext={np.round(ext,3)}",(8,16),0,.45,(0,0,200),1); rows.append(row)
        print(p,ext)
    cv2.imwrite(sys.argv[1],np.vstack(rows))
