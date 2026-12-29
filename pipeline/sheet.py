"""Contact sheet of many meshes: 3 views each, PCA aligned. sheet.py out.png cols files..."""
import sys,numpy as np,trimesh,cv2; sys.path.insert(0,__file__.rsplit('/',1)[0]); from preview import shade,VIEWS
import fast_simplification as fs
out,cols=sys.argv[1],int(sys.argv[2]); T=[]
for p in sys.argv[3:]:
    try: m=trimesh.load(p,force='mesh',process=False)
    except Exception as e: print(p,e); continue
    m.merge_vertices(merge_tex=True,merge_norm=True); nf=len(m.faces)
    if nf>60000:
        v,f=fs.simplify(np.asarray(m.vertices,np.float32),np.asarray(m.faces,np.int64),target_count=50000); m=trimesh.Trimesh(v,f,process=False)
    v=m.vertices-m.vertices.mean(0); _,_,Vt=np.linalg.svd(v[::max(1,len(v)//20000)],full_matrices=False)
    B=np.array([Vt[1],Vt[0],-Vt[2]]); 
    if np.linalg.det(B)<0: B[2]*=-1
    m2=trimesh.Trimesh(v@B.T,m.faces,process=False)
    r=np.hstack([shade(m2,VIEWS[k],260) for k in ('front','side','top')]); e=np.ptp(m2.vertices,axis=0)
    cv2.putText(r,f"{p.split('/')[-1][:26]} {nf} {e.max():.3g}",(6,14),0,.42,(0,0,200),1); T.append(r)
while len(T)%cols: T.append(np.full_like(T[0],255))
cv2.imwrite(out,np.vstack([np.hstack(T[i:i+cols]) for i in range(0,len(T),cols)]))
