"""Pack a light version of out/final for the local viewer: model/viewer/data.js"""
import numpy as np,json,base64,os,sys,shutil; sys.path.insert(0,'pipeline'); import fast_simplification as fs; from scipy.spatial import cKDTree
C=json.load(open('out/final/catalogue.json')); B=bytearray(); OUT=[]; tot=0
ED={'bone':.0042,'cartilage':.0045,'tendon':.0045,'muscle':.0062,'organ':.0070,'vessel':.0048,'nerve':.0045,'integument':.0100}; SP={'skull':.0030,'mandible':.0032,'heart':.0030,'jejunum':.0062,'colon_spiral':.006,'brain':.0032,'spinal_cord':.006,'udder':.007}
def put(a):
    global B
    while len(B)%4: B+=b'\0'
    o=len(B); B+=a.tobytes(); return o
for c in C:
    d=np.load(f"out/final/{c['id']}.npz"); v,f=d['v'],d['f'].astype(np.int64); a=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1).sum()/2; e=SP.get(c['id'],ED[c['system']]); t=max(int(a/(e*e*.433)),160); v0=v
    if len(f)>t*1.1: v,f=fs.simplify(v,f,target_count=t,agg=4)
    lo,hi=v.min(0),v.max(0); q=np.round((v-lo)/np.maximum(hi-lo,1e-9)*65535).astype(np.uint16); r=dict(id=c['id'],s=c['system'],g=c['group'],lr=int(c['side']=='LR'),la=c['latin'],en=c['en'],de=c['de'],ml=c['volume_ml'],y=c.get('layer',0),src=c['source'],lo=[round(float(x),5) for x in lo],sc=[float('%.6g'%((hi[i]-lo[i])/65535)) for i in range(3)],n=len(v),p=put(np.c_[q,np.zeros(len(q),np.uint16)]),t=len(f)*3)
    if 'target_ml' in c: r['tm']=c['target_ml']; r['ts']=c['target_source']
    if len(v)<65536: r['i']=put(f.astype(np.uint16)); r['w']=2
    else: r['i']=put(f.astype(np.uint32)); r['w']=4
    if 'uv' in d.files:
        _,j=cKDTree(v0).query(v); uv=d['uv'][j]; te=d['tend'][j]; m=uv.min(0); x=max(float(np.ptp(uv,axis=0).max()),1e-6); r['u']=put(np.round((uv-m)/x*65535).astype(np.uint16)); r['us']=round(x,5); r['um']=[round(float(k),5) for k in m]; r['k']=put(np.round(te*255).astype(np.uint8))
    OUT.append(r); tot+=len(f)*(2 if r['lr'] else 1)
os.makedirs('model/viewer',exist_ok=True); open('model/viewer/data.js','w').write('window.COW='+json.dumps(OUT,ensure_ascii=False,separators=(',',':'))+';window.COWB="'+base64.b64encode(bytes(B)).decode()+'";'); shutil.copy('vendor/three.min.js','model/viewer/three.min.js'); print(len(OUT),'parts, %.2f M faces on screen, data.js %.1f MB'%(tot/1e6,os.path.getsize('model/viewer/data.js')/1e6))
