"""label volume -> smooth muscle meshes. msurf.py labels.npz outdir sigma target_scale"""
import numpy as np,json,sys,os,glob; sys.path.insert(0,'pipeline'); from vox import *; from concurrent.futures import ThreadPoolExecutor
fn,out,sig=sys.argv[1],sys.argv[2],float(sys.argv[3]); d=np.load(fn); lab=d['lab']; IC=d['IC']; lo=d['lo']; h=float(d['h']); M=json.load(open('out/muscle_meta.json')); os.makedirs(out,exist_ok=True)
for f in glob.glob(out+'/*.npz'): os.remove(f)
import scipy.ndimage as ndi
sl=ndi.find_objects(lab.astype(np.int32)); other=(lab>0)
def go(i):
    s=sl[i] if i<len(sl) else None
    if s is None: return
    p=7; a=[max(0,x.start-p) for x in s]; b=[min(n,x.stop+p) for x,n in zip(s,lab.shape)]; w=tuple(slice(x,y) for x,y in zip(a,b)); L=lab[w]; m=(L==i+1); m=keep_big(m,.12)
    # smooth against neighbours: own share minus best competitor keeps contacts tight, a small gap mimics fascia
    f=ndi.gaussian_filter(m.astype(np.float32),sig); g=np.pad(f,1); v,fc=mesh(g,lo+(np.array(a)-1)*h,h,level=.5,smooth=10,target=None)
    if len(fc): np.savez_compressed(f"{out}/{M[i]['key']}.npz",v=v.astype(np.float32),f=fc.astype(np.int32))
with ThreadPoolExecutor(8) as ex: list(ex.map(go,range(len(M))))
for k,n in ((1,'intercostales_ext'),(2,'intercostales_int')):
    f=ndi.gaussian_filter((IC==k).astype(np.float32),.7); v,fc=mesh(np.pad(f,1),lo-h,h,level=.42,smooth=10); np.savez_compressed(f'{out}/{n}.npz',v=v.astype(np.float32),f=fc.astype(np.int32))
print(len(glob.glob(out+'/*.npz')),'meshes')
