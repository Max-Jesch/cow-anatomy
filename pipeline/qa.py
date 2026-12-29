"""Accuracy report: compares the finished model with published measurements. qa.py labels.npz"""
import numpy as np,json,sys,os; sys.path.insert(0,'pipeline'); from geom import *; from skeleton import DISC
import cv2, colorsys; from vox import winding
C=json.load(open('out/final/catalogue.json')); by={c['id']:c for c in C}; Rp={}
V=lambda n:np.load(f'out/final/{n}.npz')['v'].astype(float)
def GL(n): v=V(n); c=v.mean(0); u=np.linalg.svd(v-c,full_matrices=False)[2][0]; h=(v-c)@u; return float(np.ptp(h))*100
seg=lambda a,b:float(np.linalg.norm(np.diff(DISC[a:b+1],axis=0),axis=1).sum()*K*100)
rows=[('Withers height (cm)',P(0,128)[2]*100,'about 135, scale of the 1898 plate'),('Skull length (cm)',np.linalg.norm(np.array(json.load(open('out/head_lm.json'))['poll'])-np.array(json.load(open('out/head_lm.json'))['incisive']))*100,'real scan, not rescaled'),('Femur length (cm)',GL('femur'),'37.8 to 39.7, four complete Smithsonian cattle femora'),('Humerus length (cm)',GL('humerus'),''),('Tibia length (cm)',GL('tibia'),''),('Metacarpus length (cm)',GL('metacarpus'),''),('Metatarsus length (cm)',GL('metatarsus'),''),
('Neck, C1 to C7 (cm)',seg(0,7),'50 (Sisson, medium shorthorn cow)'),('Chest, T1 to T13 (cm)',seg(7,20),'80 (Sisson)'),('Loin, L1 to L6 (cm)',seg(20,26),'40 (Sisson)')]
M=[c for c in C if c['system']=='muscle' and 'target_ml' in c]; r=np.array([c['volume_ml']/c['target_ml'] for c in M]); pub=np.array(['estimate' not in c['target_source'] or 'Brack' in c['target_source'] for c in M]); tot=sum(c['volume_ml'] for c in C if c['system']=='muscle')*1.06/1e3
Rp['muscles']=dict(count=len(M),published=int(pub.sum()),median_error_pct=float(np.median(abs(r-1))*100),median_error_published_pct=float(np.median(abs(r[pub]-1))*100),within10=int((abs(r-1)<.10).sum()),published_within10=int((abs(r[pub]-1)<.10).sum()),total_kg_side=tot)
rows.append(('Muscle per side (kg)',tot,'about 114, boneless yield of a 151.5 kg side (AHDB)'))
sk=np.load('out/skin/skin.npz'); v,f=sk['v'].astype(float),sk['f']; bv=abs(np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum()/6)*1e3; rows.append(('Body volume (litres)',bv,'about 600, the reference animal weighed 600 kg'))
# cross sections through labels, ribeye area at rib 12/13
d=np.load(sys.argv[1]); lab,lo,h=d['lab'],d['lo'],float(d['h']); IC=d['IC']; MM=json.load(open('out/muscle_meta.json')); keys=[m['key'] for m in MM]; o=np.load('out/organ_labels.npz'); 
def ix(px): return int(((900-px)*K-lo[0])/h)
i12=ix(1052); li=keys.index('longissimus')+1; tilt=1.; area=(lab[i12]==li).sum()*h*h*1e4; rows.append(('Ribeye area, 12th/13th rib (cm2)',float(area),'70 to 90 expected for a 300 kg carcass (check not used for fitting)'))
Rp['measurements']=[dict(what=a,model=round(float(b),1),reference=c) for a,b,c in rows]
Rp['organs']=[dict(id=c['id'],en=c['en'],litres=round(c['volume_ml']/1000,2)) for c in C if c['system']=='organ']
json.dump(Rp,open('out/final/accuracy.json','w'),indent=1,ensure_ascii=False)
for a in Rp['measurements']: print('%-36s %7.1f   %s'%(a['what'],a['model'],a['reference']))
print(Rp['muscles'])
# section pictures: bones rasterised from meshes
import glob
S=3; T=[]
for px,name in ((1225,'Loin, L3'),(1052,'12th rib'),(800,'6th rib'),(600,'Shoulder'),(1540,'Hip')):
    i=ix(px); L=lab[i].T[::-1]; I=IC[i].T[::-1]; im=np.full((*L.shape,3),250,np.uint8)
    for k in np.unique(L).astype(int): 
        if k: c=colorsys.hsv_to_rgb((k*.381966)%1*.10+.97,.55+.25*((k*7)%5)/5,.62+.25*((k*3)%7)/7); im[L==k]=[int(255*c[2]),int(255*c[1]),int(255*c[0])]
    im[I>0]=(90,90,170)
    X0=lo+np.array([i*h-.004,0,0]); shp=(5,lab.shape[1],lab.shape[2]); b=np.zeros(shp,bool)
    for fn in glob.glob('out/bones/*.npz'):
        q=np.load(fn); vv=q['v'].astype(float)
        if vv[:,0].min()<X0[0]+.01 and vv[:,0].max()>X0[0]: b|=winding(vv,q['f'],X0,h,shp,axes=(2,1))
    im[b[2].T[::-1]]=(205,232,240); im=np.hstack([im[:,::-1],im]); z0=int((1.44-.35)/h) if px in(1225,1052,800) else int(1.0/h); im=im[:z0]; im=cv2.resize(im,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST); cv2.putText(im,name,(10,24),0,.7,(40,40,40),2); T.append(im[:1040])
H_=max(t.shape[0] for t in T); T=[np.vstack([t,np.full((H_-t.shape[0],t.shape[1],3),250,np.uint8)]) for t in T]; cv2.imwrite('refs/sections.png',np.hstack(T)); print(np.hstack(T).shape)
