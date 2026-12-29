"""Collect every structure into one catalogue with clean meshes, fibre coordinates and tendon masks -> out/final/*.npz + catalogue.json"""
import numpy as np,json,os,sys,glob; sys.path.insert(0,'pipeline'); import fast_simplification as fs, trimesh
from scipy.spatial import cKDTree; from concurrent.futures import ThreadPoolExecutor
MD=sys.argv[1] if len(sys.argv)>1 else 'out/m20'; OD=sys.argv[2] if len(sys.argv)>2 else 'out/org'; os.makedirs('out/final',exist_ok=True); [os.remove(f) for f in glob.glob('out/final/*.npz')]
CAT=[]; L=lambda f:(lambda d:(d['v'].astype(np.float32),d['f'].astype(np.int64)))(np.load(f))
GB='Google Body cow by Leo White, Apache-2.0, warped to this skeleton'
def dec(v,f,edge):
    """reduce to roughly the given edge length (m)"""
    a=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1).sum()/2; t=int(a/(edge*edge*.433)); 
    if len(f)>t*1.15 and t>400: v,f=fs.simplify(v,f,target_count=t,agg=3); f=f.astype(np.int64)
    return v,f
def add(key,v,f,system,group,latin,en,de,src,side='M',edge=.003,extra=None,**k):
    if len(f)==0: print('empty',key); return
    v,f=dec(np.asarray(v,np.float32),np.asarray(f,np.int64),edge) if edge else (v,f); vol=abs(float(np.einsum('ij,ij->i',v[f[:,0]].astype(float),np.cross(v[f[:,1]].astype(float),v[f[:,2]].astype(float))).sum()/6)); x=extra(v) if extra else {}
    e=np.sort(np.r_[f[:,:2],f[:,1:],f[:,[2,0]]],axis=1); vol=vol if (np.unique(e,axis=0,return_counts=True)[1]==2).mean()>.995 else 0   # an open surface has no volume
    np.savez_compressed(f'out/final/{key}.npz',v=v.astype(np.float32),f=f.astype(np.int32),**x); CAT.append(dict(id=key,system=system,group=group,side=side,latin=latin,en=en,de=de,volume_ml=round(vol*1e6,1),faces=int(len(f)),source=src,**k))
# ---- bones
from vox import winding,mesh,EDT; from scipy import ndimage as ndi
def close_plate(v,f,h=.0013,r=.0065):
    """thin bone plates can come out of the scan repair with pinholes: close them, keep everything else"""
    lo=v.min(0)-.012; sh=tuple(int(x) for x in np.ceil((v.max(0)+.012-lo)/h)); a=winding(v,f,lo,h,sh); out=EDT(~a,sampling=h); b=out<r; c=EDT(b,sampling=h)>r+.0002   # closing by distance
    c=ndi.binary_opening(c&~a,iterations=1)|a
    m=c.any(1); g=ndi.binary_fill_holes(m)&~m; n=c.sum(1); yc=np.where(m,(c*np.arange(sh[1])[None,:,None]).sum(1)/np.maximum(n,1),0); w=(m&(n<9)).astype(float); W=ndi.gaussian_filter(w,4)+1e-9; yc=ndi.gaussian_filter(yc*w,4)/W   # holes seen from the side get a plate as thick as a thin bone
    er=ndi.binary_erosion(m|g,iterations=5); g2=ndi.binary_dilation(g|(m&(n<5)&er),iterations=3)&er; c|=(np.abs(np.arange(sh[1])[None,:,None]-yc[:,None,:])<=1.9)&g2[:,None,:]; F=ndi.gaussian_filter(c.astype(np.float32),1.4)-.5
    return mesh(F,lo,h,level=0.,smooth=14)
NB={'scapula':('Scapula','Shoulder blade','Schulterblatt'),'humerus':('Humerus','Humerus','Oberarmbein'),'radius_ulna':('Radius et ulna','Radius and ulna','Speiche und Elle'),'metacarpus':('Os metacarpale III et IV','Fore cannon bone','Vordermittelfußknochen'),'metatarsus':('Os metatarsale III et IV','Hind cannon bone','Hintermittelfußknochen'),'os_coxae':('Os coxae','Hip bone','Hüftbein'),'femur':('Os femoris','Thigh bone','Oberschenkelbein'),'tibia':('Tibia','Shin bone','Schienbein'),'patella':('Patella','Kneecap','Kniescheibe'),'talus':('Talus','Talus','Sprungbein'),'calcaneus':('Calcaneus','Heel bone','Fersenbein'),'centrotarsale':('Os centroquartale','Fused central and 4th tarsal','Zentrotarsale'),'skull':('Cranium','Skull with horns','Schädel mit Hörnern'),'mandible':('Mandibula','Lower jaw','Unterkiefer'),'sacrum':('Os sacrum','Sacrum','Kreuzbein'),'scapula_cart':('Cartilago scapulae','Scapular cartilage','Schulterblattknorpel'),'xiphoid_cart':('Cartilago xiphoidea','Xiphoid cartilage','Schaufelknorpel'),'malleolar':('Os malleolare','Lateral malleolar bone','Malleolarknochen'),'tarsal_1':('Os tarsale I','First tarsal','1. Tarsalknochen'),'tarsal_2_3':('Os tarsale II et III','2nd and 3rd tarsal','2. und 3. Tarsalknochen')}
CP={'carpal_radial':'Os carpi radiale','carpal_intermediate':'Os carpi intermedium','carpal_ulnar':'Os carpi ulnare','carpal_accessory':'Os carpi accessorium','carpal_2_3':'Os carpale II et III','carpal_4':'Os carpale IV'}
M=json.load(open('out/skel_meta.json'))
def bname(n):
    if n in NB: return NB[n]
    if n in CP: return (CP[n],n.replace('carpal_','Carpal bone, ').replace('_','+'),'Vorderfußwurzelknochen')
    if n.startswith('rib'): i=n[3:]; return (f'Costa {i}',f'Rib {i}',f'{i}. Rippe')
    if n.startswith('costal_cart'): i=n[11:]; return (f'Cartilago costalis {i}',f'Costal cartilage {i}',f'{i}. Rippenknorpel')
    if n.startswith('sternebra'): return (f'Sternebra {n[9:]}',f'Sternebra {n[9:]}',f'Brustbeinsegment {n[9:]}')
    if n.startswith('Ca'): return (f'Vertebra caudalis {n[2:]}',f'Tail vertebra {n[2:]}',f'{n[2:]}. Schwanzwirbel')
    if n[0] in 'CTL' and n[1:].isdigit(): a,b,c={'C':('cervicalis','Neck','Halswirbel'),'T':('thoracica','Chest','Brustwirbel'),'L':('lumbalis','Loin','Lendenwirbel')}[n[0]]; return (f'Vertebra {a} {n[1:]}',f'{b} vertebra {n}',f'{n[1:]}. {c}')
    p=n.split('_'); limb={'fore':'front','hind':'hind'}.get(p[0],''); toe={'lat':'outer','med':'inner'}.get(p[-1],''); k=p[1]; la={'P1':'Phalanx proximalis','P2':'Phalanx media','P3':'Phalanx distalis'}.get(k,'Os sesamoideum'); en={'P1':'First toe bone','P2':'Second toe bone','P3':'Coffin bone'}.get(k,'Sesamoid bone'); de={'P1':'Fesselbein','P2':'Kronbein','P3':'Klauenbein'}.get(k,'Sesambein'); return (la,f'{en}, {limb} {toe} toe',de)
for f in sorted(glob.glob('out/bones/*.npz')):
    n=os.path.basename(f)[:-4]; v,fc=L(f); v,fc=close_plate(v.astype(float),fc) if n=='scapula' else (v,fc); la,en,de=bname(n); c=M[n].get('tissue')=='cartilage'; add(n,v,fc,'cartilage' if c else 'bone',M[n].get('group','limb'),la,en,de,M[n]['source'],'M' if M[n].get('sym') else 'LR',edge=.0016 if n in('skull','mandible') else .0018)
import trunk as TR
_ts=cKDTree(TR.SURF.reshape(-1,3)); _U=np.cumsum(np.r_['1',np.zeros((len(TR.RR),1)),np.linalg.norm(np.diff(TR.SURF,axis=1),axis=2)],axis=1); _Rr=np.cumsum(np.r_['0',np.zeros((1,TR.NU)),np.linalg.norm(np.diff(TR.SURF,axis=0),axis=2)],axis=0); from scipy.ndimage import gaussian_filter as _gf; _Rr=_gf(_Rr,(4,12)); _U=_gf(_U,(10,2)); _tu=TR.Tu/np.linalg.norm(TR.Tu,axis=2,keepdims=True); _tr=TR.Tr/np.linalg.norm(TR.Tr,axis=2,keepdims=True)
WF=dict(transversus_abd=(1,0),obliquus_int=(.75,-.66),obliquus_ext=(.66,.75),rectus_abd=(0,1),rectus_thoracis=(0,1),intercostales_ext=(.6,.8),intercostales_int=(.6,-.8),cutaneus_trunci=(.10,-1.))
def wallfib(k):
    a,b=WF[k]; n=np.hypot(a,b); a,b=a/n,b/n
    def fn(v):
        d,i=_ts.query(v,k=4); w=1/(d+1e-3); w/=w.sum(1,keepdims=True); U=(_U.reshape(-1)[i]*w).sum(1); R=(_Rr.reshape(-1)[i]*w).sum(1); g=a*_tu.reshape(-1,3)[i[:,0]]+b*_tr.reshape(-1,3)[i[:,0]]; g/=np.linalg.norm(g,axis=1,keepdims=True)+1e-9; return dict(uv=np.c_[a*U+b*R,a*R-b*U].astype(np.float32),fib=g.astype(np.float32),tend=np.zeros(len(v),np.float32))
    return fn
# ---- muscles with fibre coordinates
S=np.load('out/muscle_S.npz'); F=np.load('out/muscle_F.npz'); MM=json.load(open('out/muscle_meta.json'))+json.load(open('out/drape_meta.json'))
def fibre(k,meta):
    if k in WF: return wallfib(k)
    if k in S.files:
        s=S[k].astype(float); fb=F[k].astype(float); ns,nt=s.shape[:2]; p=s.reshape(-1,3); fv=fb.reshape(-1,3); T=cKDTree(p); wall=ns==1
        if not wall:
            along=np.r_[0,np.cumsum(np.linalg.norm(np.diff(s,axis=0),axis=2).mean(1))]; wd=np.linalg.norm(np.diff(s,axis=1),axis=2).mean(0); across=np.r_[0,np.cumsum(wd)]; A=np.repeat(along,nt); B=np.tile(across,ns); sp=np.repeat(np.linspace(0,1,ns),nt)
        def fn(v):
            d,i=T.query(v,k=4); w=1/(d+1e-4); w/=w.sum(1,keepdims=True); g=(fv[i]*w[...,None]).sum(1); g/=np.linalg.norm(g,axis=1,keepdims=True)+1e-9
            if wall: r=np.cross(g,[0,1,0.]); u=np.c_[(v*g).sum(1),(v*r).sum(1)]; return dict(uv=u.astype(np.float32),fib=g.astype(np.float32),tend=np.zeros(len(v),np.float32))
            x=v-p[i[:,0]]; ds=(x*fv[i[:,0]]).sum(1); off=x-ds[:,None]*fv[i[:,0]]; u=np.c_[A[i[:,0]]+ds,(B[i]*w).sum(1)+.8*np.linalg.norm(off,axis=1)]; q=(sp[i]*w).sum(1); a,b=meta.get('tendon',(0,0)); t=np.maximum(np.clip(1-(q)/(max(a,.012)),0,1),np.clip(1-(1-q)/(max(b,.012)),0,1)); return dict(uv=u.astype(np.float32),fib=g.astype(np.float32),tend=np.clip(t*1.6,0,1).astype(np.float32))
        return fn
    fd=meta.get('fib')
    def fn(v):
        if fd: g=np.tile([-fd[0],0,-fd[1]],(len(v),1)).astype(float)
        else: c=np.array([.32,.13,1.02]) if 'cerv' in k else np.array([.20,.12,1.16]); g=c-v; g[:,1]*=.4     # trapezius fibres converge on the scapular spine
        g/=np.linalg.norm(g,axis=1,keepdims=True)+1e-9; r=np.cross(g,[0,1,0.]); return dict(uv=np.c_[(v*g).sum(1),(v*r).sum(1)].astype(np.float32),fib=g.astype(np.float32),tend=np.zeros(len(v),np.float32))
    return fn
SRC={'AHDB':'AHDB Beef Yield Guide 2019','B91':'Brackebusch et al. 1991','B91/e':'Brackebusch et al. 1991 and estimate','e':'estimate from group totals and textbook proportions'}
for m in MM:
    f=f"{MD}/{m['key']}.npz"
    if not os.path.exists(f): print('missing',m['key']); continue
    v,fc=L(f); add(m['key'],v,fc,'muscle',m['group'],m['latin'],m['en'],m['de'],'origin, insertion and course from Sisson 1914 and the 1898 plates; volume solved','LR',edge=.0030,extra=fibre(m['key'],m),target_ml=round(m['kg']/1.06*1000),target_source=SRC.get(m['src'],m['src']),layer=m.get('layer',0))
for k,la,en,de,(a,b) in (('intercostales_ext','Mm. intercostales externi','External intercostals','Äußere Zwischenrippenmuskeln',(.6,.8)),('intercostales_int','Mm. intercostales interni','Internal intercostals','Innere Zwischenrippenmuskeln',(.6,-.8))):
    fn=wallfib(k)
    v,fc=L(f'{MD}/{k}.npz'); add(k,v,fc,'muscle','thorax',la,en,de,'space between the ribs','LR',edge=.0030,extra=fn,layer=0)
# ---- organs
for o in json.load(open('out/organ_meta.json')):
    f=f"{OD}/{o['key']}.npz"
    if not os.path.exists(f): continue
    v,fc=L(f); add(o['key'],v,fc,'vessel' if o['group']=='vessel' else 'organ',o['group'],o['latin'],o['en'],o['de'],o['src'],'M',edge={'heart':.0011,'arteries':None,'veins':None,'jejunum':None,'colon_spiral':None}.get(o['key'],.0034),**({'length_m':o['length_m']} if 'length_m' in o else {}))
# ---- reference cow parts kept: tongue, larynx, hyoid, brain, nerves, urogenital
def gb(key,pat,system,group,la,en,de,to=None):
    V=[];Fc=[];n=0
    for f in sorted(glob.glob(f'out/gb/{pat}*.npz')): v,fc=L(f); V.append(v);Fc.append(fc+n);n+=len(v)
    if to is not None: V=[np.vstack(V)]; V[0]=V[0]-V[0].mean(0)+np.array(to,np.float32); Fc=[np.vstack(Fc)]
    add(key,np.vstack(V),np.vstack(Fc),system,group,la,en,de,GB,'M',edge=None)
gb('tongue','Digestive_system__TONGUE__000','organ','digestive','Lingua','Tongue','Zunge'); gb('larynx','Respiratory_system__laryngeal','organ','airway','Larynx','Larynx','Kehlkopf'); gb('hyoid','Respiratory_system__hyoid','bone','head','Apparatus hyoideus','Hyoid bones','Zungenbein'); gb('brain','brain_cranial_nerves__brain','nerve','head','Encephalon','Brain','Gehirn'); gb('cranial_nerves','brain_cranial_nerves__nerves','nerve','head','Nervi craniales','Cranial nerves','Hirnnerven'); gb('uterus_vagina','Urinary_Reproductive_System__reproductive_out','organ','urogenital','Uterus et vagina','Uterus and vagina','Gebärmutter und Scheide'); gb('ovaries','Urinary_Reproductive_System__ovary','organ','urogenital','Ovaria','Ovaries','Eierstöcke'); gb('urinary_bladder','Urinary_Reproductive_System__bladder__','organ','urogenital','Vesica urinaria','Urinary bladder','Harnblase'); gb('ureters','Urinary_Reproductive_System__ureter','organ','urogenital','Ureteres','Ureters','Harnleiter'); gb('gallbladder','Digestive_system__gallbladder','organ','liver','Vesica fellea','Gall bladder','Gallenblase',to=[(900-992)*.001444,-.172,(1065-352)*.001444])
# ---- soft parts and skin
SG=dict(tendon='tendon',ligament='tendon',disc='cartilage',nerve='nerve',eye='organ',hoof='integument',udder='organ')
for s in json.load(open('out/soft_meta.json')): v,fc=L(f"out/soft/{s['key']}.npz"); add(s['key'],v,fc,SG[s['group']],s['group'],s['latin'],s['en'],s['de'],s['src'],'M' if s['sym'] else 'LR',edge=None if s['group'] in('tendon','ligament','disc') else .0028)
for k,la,en,de,side in (('skin','Integumentum commune','Hide','Haut','M'),('ear','Auricula','Ear','Ohr','LR'),('tail_switch','Cirrus caudae','Tail switch','Schwanzquaste','M')): v,fc=L(f'out/skin/{k}.npz'); add(k,v,fc,'integument','skin',la,en,de,'envelope over the finished anatomy, outline from the 1898 plate',side,edge=.0060 if k=='skin' else .003)
json.dump(CAT,open('out/final/catalogue.json','w'),indent=1,ensure_ascii=False)
import collections; c=collections.Counter(x['system'] for x in CAT); n=sum(2 if x['side']=='LR' else 1 for x in CAT); print(len(CAT),'unique structures,',n,'with both sides |',dict(c)); print('faces unique %.2f M, with both sides %.2f M'%(sum(x['faces'] for x in CAT)/1e6,sum(x['faces']*(2 if x['side']=='LR' else 1) for x in CAT)/1e6))
