"""1-D pitch + yaw-flip registration of plane-aligned vertebrae to reference vertebra (also plane aligned)."""
import numpy as np,trimesh,sys,cv2; sys.path.insert(0,'pipeline')
from scipy.spatial import cKDTree
from register import B
from concurrent.futures import ProcessPoolExecutor
import fast_simplification as fs
from preview import shade
R={'c1_deer':(195,),'c1_deer2':(195,),'c2_deer':(194,),'c2_deer2':(194,),'c2_sheep':(194,),'c3_deer':(193,),'c4_deer':(192,),'c5_deer':(191,),'c67':(189,190),'t_deer':(118,),'t_deer2':(112,),'l_bos':(94,),'l_deer':(94,),'l1_deer':(98,),'sac_deer':(86,),'sac_wtd':(86,)}
def ref(ids):
    out=[]
    for i in ids:
        d=np.load(B(i)[0]); v,f=d['v'],d['f']
        if abs(v[:,1].mean())>.2: n=len(v); v=np.r_[v,v*[1,-1,1]]; f=np.r_[f,f[:,::-1]+n]
        out.append(trimesh.Trimesh(v-[v[:,0].mean(),0,v[:,2].mean()],f,process=False))
    return out
VW=np.array([[-1,0,0],[0,0,1],[0,1,0.]]); VF=np.array([[0,1,0],[0,0,1],[1,0,0.]])
def go(k):
    d=np.load(f'out/sym/{k}.npz'); v,f=d['v'].astype(float),d['f']; m=trimesh.Trimesh(v,f,process=False); a=trimesh.sample.sample_surface(m,2500,seed=1)[0]; res=[]
    for ri,r in enumerate(ref(R[k])):
        b=trimesh.sample.sample_surface(r,2500,seed=1)[0]; tb=cKDTree(b); rb=np.sqrt((b**2).sum(1).mean())
        for yaw in (0,1):
            a0=a*[-1,-1,1] if yaw else a.copy(); 
            for th in np.deg2rad(np.arange(0,360,6)):
                c,s=np.cos(th),np.sin(th); M=np.array([[c,0,s],[0,1,0],[-s,0,c]]); q=a0@M.T; q-=[q[:,0].mean(),0,q[:,2].mean()]; sc=rb/np.sqrt((q**2).sum(1).mean()); q*=sc; t=np.zeros(3)
                for it in range(12):
                    dd,i=tb.query(q+t); g=dd<np.quantile(dd,.8); t+=(b[i[g]]-q[g]-t).mean(0)*[1,0,1]
                e=tb.query(q+t)[0].mean()+cKDTree(q+t).query(b)[0].mean(); res.append((e/rb,ri,yaw,np.degrees(th),sc))
    res.sort(); pick=[]
    for x in res:
        if all(not(x[1]==p[1] and x[2]==p[2] and min(abs(x[3]-p[3]),360-abs(x[3]-p[3]))<35) for p in pick): pick.append(x)
        if len(pick)==4: break
    r=ref(R[k])[pick[0][1]]; row=[shade(r,VW,200,(150,190,230)),shade(r,VF,200,(150,190,230))]
    if len(f)>40000: vs,ff=fs.simplify(v.astype(np.float32),f.astype(np.int64),target_count=30000)
    else: vs,ff=v,f
    for e,ri,yaw,th,sc in pick:
        w=vs*[-1,-1,1] if yaw else vs; c,s=np.cos(np.radians(th)),np.sin(np.radians(th)); w=w@np.array([[c,0,s],[0,1,0],[-s,0,c]]).T; mm=trimesh.Trimesh(w,ff,process=False)
        im=np.hstack([shade(mm,VW,200),shade(mm,VF,200)]); cv2.putText(im,f'{e:.3f} y{yaw} {th:.0f}',(5,12),0,.4,(0,0,200),1); row.append(im)
    im=np.hstack(row); cv2.putText(im,k,(5,195),0,.45,(0,0,0),1); return im,k,[(round(float(p[0]),3),p[1],p[2],round(float(p[3]))) for p in pick]
if __name__=='__main__':
    with ProcessPoolExecutor(8) as ex: o=list(ex.map(go,R))
    for x in o: print(x[1],x[2])
    h=(len(o)+1)//2; cv2.imwrite('refs/p1.png',np.vstack([x[0] for x in o[:h]])); cv2.imwrite('refs/p2.png',np.vstack([x[0] for x in o[h:]]))
