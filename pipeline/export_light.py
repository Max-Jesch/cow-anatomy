"""Light version for websites and games: all parts in one small file.
export_light.py [--faces 280000] [--systems bone,muscle] [--skip id,id] [--out light]
Writes <out>/cow_light.json (names, offsets), <out>/cow_light.bin.gz (geometry), <out>/cow_light.js (loader), <out>/preview.html (opens by double-click)

Coordinates: metres, X towards the head, Y up, Z towards the animal's right (right handed). Paired parts are stored once, for the right
side (Z > 0), and carry "mirror": 1; the left side is the same mesh with Z negated.

budget(), reduce() and encode() can be imported by a script that builds its own selection, such as the website's src/cow.py."""
import numpy as np,json,gzip,base64,os,argparse; import fast_simplification as fs; from scipy.spatial import cKDTree
WEIGHT={'skull':2.2,'mandible':1.6,'heart':1.5,'jejunum':1.3,'colon_spiral':1.2,'arteries':5.,'veins':5.,'scapula':1.5,'obliquus_ext':2.2,'obliquus_int':2.2,'rectus_abd':2.2,'transversus_abd':2.2,'skin':1.2,'udder':1.3}
SYSW={'bone':1.25,'muscle':1.,'organ':1.,'vessel':1.,'cartilage':.8,'tendon':.7,'nerve':.6,'integument':1.}
def load(root='out/final'):
    """all finished parts, turned to the axes above, as dicts with v, f, w (share of the triangles) and, for muscles, uv and ten"""
    R=[]
    for c in json.load(open(root+'/catalogue.json')):
        d=np.load(f"{root}/{c['id']}.npz"); v,f=d['v'].astype(np.float32),d['f'].astype(np.int64); a=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1).sum()/2
        v=np.c_[v[:,0],v[:,2],-v[:,1]]; mir=c['side']=='LR'
        if mir: v[:,2]*=-1; f=f[:,::-1]
        e=dict(c,v=v,f=f,mirror=mir,w=a**.72*SYSW[c['system']]*WEIGHT.get(c['id'],1.))
        if 'uv' in d.files: e['uv'],e['ten']=d['uv'],d['tend']
        R.append(e)
    return R
def budget(parts,total):
    """triangles per part: small parts keep a minimum, nobody gets more than it has (or than 16 bit indices allow)"""
    w=np.array([p['w'] for p in parts]); n=np.array([min(len(p['f']),110000) for p in parts]); lo=np.minimum(n,72); s=total/w.sum()
    for _ in range(40): t=np.clip(w*s,lo,n); s*=total/t.sum()
    return np.clip(w*s,lo,n).astype(int)
def reduce(p,t):
    """simplified copy of a part; fibre coordinates and tendon share follow the nearest original point"""
    v,f=p['v'],p['f']
    if len(f)>t: v,f=fs.simplify(v.astype(np.float32),f.astype(np.int32),target_count=int(t),agg=p.get('agg',2 if p['system'] in('vessel','nerve') else 4))
    f=f.astype(np.int64); f=f[(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2])]; q=dict(p,v=v,f=f)
    if 'uv' in p: _,j=cKDTree(p['v']).query(v); q['uv'],q['ten']=p['uv'][j],np.round(p['ten'][j]*15)
    return q
zz=lambda x:((x<<1)^(x>>31)).astype(np.uint32)
def planes(x):  # low bytes then high bytes compress far better than interleaved values
    x=x.astype('<u2'); return np.concatenate([(x&255).astype(np.uint8),(x>>8).astype(np.uint8)])
def encode(parts,keep):
    """list of small dicts plus one block of bytes. keep(p) gives the fields to store with a part. ten runs from 0 to 15; 16 marks a cut face"""
    B=bytearray(); P=[]
    def put(a): o=len(B); B.extend(a.tobytes()); return o
    for q_ in parts:
        p,f=q_['v'].astype(float),q_['f']; u,first=np.unique(f.ravel(),return_index=True); order=u[np.argsort(first)]; inv=np.full(len(p),-1); inv[order]=np.arange(len(order)); f=inv[f]; p=p[order]; assert len(p)<65536,q_['id']
        lo,hi=p.min(0),p.max(0); sc=np.maximum((hi-lo)/8191,1e-9); q=np.round((p-lo)/sc).astype(np.int32); dq=zz(np.diff(q,axis=0,prepend=np.zeros((1,3),np.int32))); fl=f.ravel(); hw=np.maximum.accumulate(np.r_[0,fl[:-1]+1])
        e=dict(keep(q_),n=len(p),t=len(f),lo=[round(float(x),5) for x in lo],sc=[float('%.5g'%x) for x in sc])
        if q_['mirror']: e['mirror']=1
        e['p']=put(planes(dq.T.ravel())); e['i']=put(planes((hw-fl).astype(np.uint32)))
        if 'uv' in q_:  # fibre coordinates in metres (x along the fibres, y across, 0.5 mm steps) and tendon share per vertex
            o=np.round(q_['uv'][order]*2000).astype(np.int32); e['u']=put(planes(zz(np.diff(o,axis=0,prepend=np.zeros((1,2),np.int32))).T.ravel())); e['k']=put(np.diff(q_['ten'][order].astype(np.int8),prepend=np.int8(0)).astype(np.int8))
        P.append(e)
    return P,bytes(B)
DECODER='''function decodeCow(meta,B){
  const u16=(o,n,k)=>B[o+k]|B[o+n+k]<<8, zz=x=>(x>>>1)^-(x&1);
  return meta.parts.map(m=>{
    const n=m.n,N3=n*3,position=new Float32Array(N3);
    for(let a=0;a<3;a++){let v=0;for(let i=0;i<n;i++){v+=zz(u16(m.p,N3,a*n+i));position[i*3+a]=m.lo[a]+v*m.sc[a]}}
    const T=m.t*3,index=new Uint16Array(T);let hi=0;for(let i=0;i<T;i++){const x=hi-u16(m.i,T,i);index[i]=x;if(x>=hi)hi=x+1}
    const out={...m,position,index};
    if(m.u!==undefined){const U=new Float32Array(n*2),K=new Uint8Array(n);let k=0;
      for(let a=0;a<2;a++){let v=0;for(let i=0;i<n;i++){v+=zz(u16(m.u,n*2,a*n+i));U[i*2+a]=v/2000}}
      for(let i=0;i<n;i++){k=(k+B[m.k+i])&255;K[i]=k*15}out.uv=U;out.tendon=K}
    return out})}
'''
LOADER='''// Decoder for cow_light. No dependencies.
// const parts = await loadCow('cow_light.json', 'cow_light.bin.gz');  each part: {id, sys, en, la, de, mirror, position:Float32Array, index:Uint16Array, uv?:Float32Array (muscles: metres along / across the fibres), tendon?:Uint8Array (0 meat, 225 tendon, 240 cut face)}
async function gunzip(buf){return new Uint8Array(await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())}
'''+DECODER+'''async function loadCow(json,bin){const [m,b]=await Promise.all([fetch(json).then(r=>r.json()),fetch(bin).then(r=>r.arrayBuffer())]);return decodeCow(m,await gunzip(b))}
'''
def keep(c):
    e=dict(id=c['id'],sys=c['system'],grp=c['group'],la=c['latin'],en=c['en'],de=c['de'],ml=round(c['volume_ml']))
    if 'layer' in c: e['layer']=c['layer']
    return e
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--faces',type=int,default=280000); ap.add_argument('--systems',default=''); ap.add_argument('--skip',default=''); ap.add_argument('--out',default='light'); A=ap.parse_args()
    M=[p for p in load() if (not A.systems or p['system'] in A.systems.split(',')) and p['id'] not in A.skip.split(',')]
    M=[reduce(p,t) for p,t in zip(M,budget(M,A.faces))]; P,B=encode(M,keep)
    os.makedirs(A.out,exist_ok=True); gz=gzip.compress(B,9,mtime=0); js=json.dumps(dict(unit='m',axes='X head, Y up, Z right',credits='see CREDITS.md',parts=P),ensure_ascii=False,separators=(',',':')); open(f'{A.out}/cow_light.bin.gz','wb').write(gz); open(f'{A.out}/cow_light.json','w').write(js)
    open(f'{A.out}/cow_light.js','w').write(LOADER); t=open('pipeline/light_preview.html').read(); open(f'{A.out}/preview.html','w').write(t.replace('/*THREE*/',open('vendor/three.min.js').read()).replace('/*LOADER*/',LOADER).replace('/*META*/',js).replace('/*BIN*/',base64.b64encode(gz).decode()))
    print(f"{len(P)} parts, {sum(e['t'] for e in P)/1e3:.0f}k triangles stored, {sum(e['t']*(1+e.get('mirror',0)) for e in P)/1e3:.0f}k on screen, {sum(e['n'] for e in P)/1e3:.0f}k vertices"); print(f"geometry {len(gz)/1e6:.2f} MB, names {len(gzip.compress(js.encode()))/1e6:.3f} MB compressed ({len(js)/1e6:.2f} raw)")
