"""grid views of bones in anatomical frame, centred on bbox centre and scaled so max extent=1. saves out/uni/<k>.npz"""
import numpy as np,trimesh,sys,cv2,os; sys.path.insert(0,'pipeline')
import fast_simplification as fs
from preview import shade
def panel(v,f,k,S=430,views=('lat','front')):
    if len(f)>50000: v,f=fs.simplify(v.astype(np.float32),f.astype(np.int64),target_count=40000)
    m=trimesh.Trimesh(v,f,process=False); fit=(np.array([-.55,-.55,-9]),np.array([.55,.55,9])); row=[]
    R={'lat':np.array([[-1,0,0],[0,0,1],[0,1,0.]]),'front':np.array([[0,1,0],[0,0,1],[1,0,0.]]),'top':np.array([[0,1,0],[1,0,0],[0,0,-1.]])@np.diag([1,1,-1])}
    for w in views:
        a=shade(m,R[w],S,fit=fit); sc=(S-12)/1.1; sg=-1 if w=='lat' else 1
        for g in np.arange(-.5,.51,.1):
            X=int(S/2+g*sc); Y=int(S/2-g*sc); cv2.line(a,(X,0),(X,S),(210,170,120),1); cv2.line(a,(0,Y),(S,Y),(210,170,120),1)
            cv2.putText(a,f'{sg*g:.1f}',(X+1,S-3),0,.32,(0,0,200),1); cv2.putText(a,f'{g:.1f}',(1,Y-1),0,.32,(0,0,200),1)
        cv2.putText(a,k+' '+w,(26,13),0,.42,(0,0,0),1); row.append(a)
    return np.hstack(row)
if __name__=='__main__':
    out,cols=sys.argv[1],int(sys.argv[2]); os.makedirs('out/uni',exist_ok=True); T=[]
    for p in sys.argv[3:]:
        k=p.split('/')[-1][:-4]; d=np.load(p); v=d['v'].astype(float); v-=(v.min(0)+v.max(0))/2; v/=np.ptp(v,axis=0).max(); np.savez_compressed(f'out/uni/{k}.npz',v=v.astype(np.float32),f=d['f']); T.append(panel(v,d['f'],k))
    while len(T)%cols: T.append(np.full_like(T[0],255))
    cv2.imwrite(out,np.vstack([np.hstack(T[i:i+cols]) for i in range(0,len(T),cols)]))
