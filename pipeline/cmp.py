import sys,numpy as np,trimesh,cv2; sys.path.insert(0,'pipeline')
import fast_simplification as fs
from preview import shade
from register import P,ref
# canonical views: lateral (from left, +Y), cranial (from +X), medial (-Y), top
VW={'lat':np.array([[-1,0,0],[0,0,1],[0,1,0.]]),'cran':np.array([[0,1,0],[0,0,1],[1,0,0.]]),'med':np.array([[1,0,0],[0,0,1],[0,-1,0.]]),'top':np.array([[-1,0,0],[0,-1,0],[0,0,1.]]),'caud':np.array([[0,-1,0],[0,0,1],[-1,0,0.]])}
out=sys.argv[1]; vs=sys.argv[2].split(','); cols=int(sys.argv[3]); T=[]
for k in sys.argv[4:]:
    r=ref(*P[k][1:]); d=np.load(f'out/reg/{k}.npz'); v,f=d['v'],d['f']
    if len(f)>50000: v,f=fs.simplify(v,f.astype(np.int64),target_count=45000)
    m=trimesh.Trimesh(v,f,process=False); c=[]
    for w in vs:
        R=VW[w]; A=np.vstack([r.vertices@R.T,m.vertices@R.T]); fit=(A.min(0),A.max(0))
        c+= [shade(r,R,230,(150,190,230),fit),shade(m,R,230,(225,215,195),fit)]
    t=np.hstack(c); cv2.putText(t,k+' '+' '.join(vs),(5,13),0,.42,(0,0,200),1); t[:, -2:]=0; T.append(t)
while len(T)%cols: T.append(np.full_like(T[0],255))
cv2.imwrite(out,np.vstack([np.hstack(T[i:i+cols]) for i in range(0,len(T),cols)]))
