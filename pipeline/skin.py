"""Outer skin: closed envelope over muscles, bones, tendons, udder, pinned to the 1898 outline; plus ears and tail switch.
skin.py labels.npz muscle_dir"""
import numpy as np,json,sys,os,glob; sys.path.insert(0,'pipeline'); from geom import *; from vox import *; import scipy.ndimage as ndi, trimesh
from matplotlib.path import Path as MP
from skeleton import TAIL
LABF,MD=sys.argv[1],sys.argv[2]; H=.0033; LO=np.array([-1.26,-.02,-.004]); SH=tuple(int(round(x/H)) for x in (2.52,.42,1.46)); X,Y,Z=[LO[i]+(np.arange(SH[i])+.5)*H for i in range(3)]
d=np.load(LABF); h0=float(d['h']); l0=d['lo']; m=(d['lab']>0)|(d['IC']>0); ix,iy,iz=[((a-l)/h0).astype(int) for a,l in zip((X,Y,Z),l0)]
def pick(i,n): return np.clip(i,0,n-1),(i>=0)&(i<n)
(ix,ox),(iy,oy),(iz,oz)=pick(ix,m.shape[0]),pick(iy,m.shape[1]),pick(iz,m.shape[2]); occ=m[np.ix_(ix,iy,iz)]&ox[:,None,None]&oy[None,:,None]&oz[None,None,:]
def add(v,f):
    a=np.maximum(((v.min(0)-LO)/H).astype(int)-2,0); b=np.minimum(((v.max(0)-LO)/H).astype(int)+3,SH)
    if (b>a).all(): occ[a[0]:b[0],a[1]:b[1],a[2]:b[2]]|=winding(v,f,LO+a*H,H,tuple(int(x) for x in b-a))
SM={x['key']:x for x in json.load(open('out/soft_meta.json'))}
horn=None
for f in glob.glob('out/bones/*.npz')+glob.glob('out/soft/*.npz')+glob.glob(MD+'/deltoideus_scap.npz')+glob.glob(MD+'/trapezius*.npz')+['out/trunk.npz']:
    n=os.path.basename(f)[:-4]; q=np.load(f); v,fc=q['v'].astype(float),q['f']
    if n.startswith('hoof') or n in('spinal_cord',): continue
    if n=='skull':
        # keep the horns out of the skin: cut everything lateral of the horn base above the orbit
        t=v[fc].mean(1); fc=fc[~((t[:,1].__abs__()>.115)&(t[:,2]>P(0,235)[2]))]
        s=v[np.unique(fc)]; add(v,fc); continue
    add(v,fc)
PXg,PYg=np.meshgrid(900-X/K,1065-Z/K,indexing='ij')
SK=np.array([(66,452),(74,430),(92,408),(104,392),(122,350),(146,292),(170,232),(196,176),(222,146),(248,140),(268,152),(290,160),(345,157),(445,156),(520,148),(600,138),(660,130),(700,128),(760,133),(820,142),(900,147),(1000,150),(1100,148),(1180,144),(1240,139),(1290,133),(1330,125),(1400,110),(1460,104),(1500,98),(1550,85),(1600,87),(1640,102),(1670,135),(1690,180),(1699,240),(1702,400),(1701,520),(1676,520),(1672,300),(1664,205),(1652,215),(1640,235),(1560,262),(1450,330),(1310,330),(1262,560),(1190,690),(1125,707),(1060,692),(1000,684),(900,674),(850,680),(775,700),(700,718),(640,722),(600,706),(560,680),(520,642),(482,596),(440,546),(400,504),(362,474),(330,464),(300,478),(262,480),(200,492),(150,500),(100,494),(76,476)],float)
from scipy.interpolate import splprep,splev
inside=MP(SK).contains_points(np.c_[PXg.ravel(),PYg.ravel()]).reshape(PXg.shape); sd=EDT(inside,sampling=H)
# median fill: crest, dewlap, brisket, muzzle. half width of the fill grows with distance from the outline
wid=np.interp(sd,[0,.004,.02,.05,.10],[0,.006,.013,.020,.026]); neck=(PXg<640)|(PYg<200); wid=np.where(neck|(PYg>560),wid,wid*.8)
occ|=(np.abs(Y)[None,:,None]<wid[:,None,:])
# soft tissue of the face: muzzle, lips, cheeks
def blob(px,py,y,r): c=P(px,py,y); return ((X[:,None,None]-c[0])/r[0])**2+((np.abs(Y)[None,:,None]-c[1])/r[1])**2+((Z[None,None,:]-c[2])/r[2])**2<1
for b in [(92,436,.030,(.036,.034,.040)),(108,420,.030,(.040,.034,.044)),(104,466,.020,(.044,.032,.026)),(132,392,.022,(.045,.032,.055)),(128,478,.018,(.050,.030,.022)),(150,436,.040,(.055,.022,.040)),(200,420,.056,(.060,.020,.045)),(176,292,.092,(.036,.020,.036))]: occ|=blob(*b)
pad=22; o=np.pad(occ,pad); my=int(round((0-LO[1])/H))+pad   # mirror across the midline for a correct closing
o[:,:my]=o[:,my:2*my][:,::-1]
def close(o,r): D=EDT(~o,sampling=H)<=r; return EDT(D,sampling=H)>r
c1=close(o,.060); zz=np.pad(Z,pad,mode='edge')[None,None,:]; c2=close(o,.024); c3=close(o,.013); hd=np.pad(X,pad,mode='edge')[:,None,None]>.80; c=np.where(hd,close(o,.028),np.where(zz<.30,c3,np.where(zz<.62,c2,c1)))|o; c=c[pad:-pad,pad:-pad,pad:-pad]
sdf=(EDT(~c,sampling=H)-EDT(c,sampling=H)).astype(np.float32); s1=ndi.gaussian_filter(sdf,1.5); s2_=ndi.gaussian_filter(sdf,4.0); wz=np.interp(Z,[0,.30,.60,.75],[0,.25,.9,1])[None,None,:]*np.interp(X,[.80,.95],[1,.35])[:,None,None]; sm=s1*(1-wz)+s2_*wz; sm=np.minimum(sm,sdf+.006); thick=np.interp(Z,[0,.12,.40,.62,.9,1.4],[.0050,.0055,.0065,.010,.011,.010])[None,None,:]; f=thick-sm
# eye opening and hoof line
eye=np.load('out/soft/eyeball.npz')['v'].mean(0); de=np.sqrt((X[:,None,None]-eye[0])**2+((Z[None,None,:]-eye[2]-(X[:,None,None]-eye[0])*.25)*1.6)**2); f=np.where((Y[None,:,None]>eye[1]-.002),np.minimum(f,de-.0155),f)
f=np.minimum(f,np.where(Z<.062,np.interp(X,[-1.1,.2,.21,.6],[1,1,1,1])[:,None,None]*(Z[None,None,:]-.036),1.))
# nostril
nz=P(72,424,.040); dn=np.sqrt(((X[:,None,None]-nz[0])/1.)**2+((Y[None,:,None]-nz[1])/.75)**2+((Z[None,None,:]-nz[2])/1.25)**2); f=np.minimum(f,(dn-.0125)*.8)
mx_=np.interp(900-X/K,[60,80,110,150,185],[468,470,466,456,446]); gm=np.abs((1065-Z/K)[None,:]-mx_[:,None])*K; gm=np.where(((900-X/K)<182)[:,None],gm,1.); f=f-.0075*np.exp(-(gm/.0042)**2)[:,None,:]
f=ndi.gaussian_filter(f,.8); half=f.copy(); half[:,Y<-.0001]=-.01; j=np.argmin(abs(Y)); ff_=np.concatenate([f[:,j:][:,::-1],f[:,j:]],1) if abs(Y[j])<1e-3 else np.concatenate([f[:,Y>0][:,::-1],f[:,Y>0]],1); lo=np.array([LO[0],-(Y>0).sum()*H,LO[2]]); v,fc=mesh(np.pad(ff_,1,constant_values=-.01),lo-H,H,level=0.,smooth=14); 
t=trimesh.Trimesh(v,fc,process=False); cc=trimesh.graph.connected_components(t.face_adjacency,nodes=np.arange(len(fc)),min_len=100); big=max(cc,key=len); fc=fc[big]; u,i=np.unique(fc,return_inverse=True); v,fc=v[u],i.reshape(-1,3)
os.makedirs('out/skin',exist_ok=True); np.savez_compressed('out/skin/skin.npz',v=v.astype(np.float32),f=fc.astype(np.int32)); print('skin',len(fc),'faces, body volume %.0f L'%(trimesh.Trimesh(v,fc,process=False).volume*1e3), 'extent',np.ptp(v,axis=0).round(2))
# ears: cupped leaf, 19 cm long, directed sideways and slightly back
n,mm=60,34; s=np.linspace(0,1,n); w=np.linspace(-1,1,mm); base=P(262,196,.088); ax=unit([-.66,.72,.10]); up=unit(np.array([.18,.05,1.])-np.dot([.18,.05,1.],ax)*ax); fr=np.cross(ax,up); fr=fr if fr[0]>0 else -fr; W=np.interp(s,[0,.12,.4,.7,.9,1],[.017,.030,.050,.043,.022,.004]); cup=np.interp(s,[0,.2,.6,1],[2.5,1.9,1.05,.7])
G=np.array([base+ax*.19*a+up*(-.020*np.sin(a*2.4))+up*(wd*np.sin(cu*ww)/np.sin(cu) if cu<1.57 else wd*np.sin(cu*ww))*1.+fr*(-(1-np.cos(cu*ww))*wd*.75+.010) for a,wd,cu in zip(s,W,cup) for ww in w]).reshape(n,mm,3); N=np.cross(np.gradient(G,axis=0),np.gradient(G,axis=1)); N/=np.linalg.norm(N,axis=2,keepdims=True)+1e-12; th=np.interp(s,[0,.3,1],[.0042,.0026,.0014])[:,None,None]; A,B=(G+N*th).reshape(-1,3),(G-N*th).reshape(-1,3); i,j=np.meshgrid(np.arange(n-1),np.arange(mm-1),indexing='ij'); q=(i*mm+j).ravel(); f1=np.r_[np.c_[q,q+1,q+mm+1],np.c_[q,q+mm+1,q+mm]]; o=n*mm; rim=np.r_[np.arange(mm-1),(np.arange(n-1)+1)*mm-1,(n*mm-1)-np.arange(mm-1),(np.arange(n-1,0,-1))*mm]; nx=np.roll(rim,-1); tm=trimesh.Trimesh(np.r_[A,B],np.r_[f1,f1[:,::-1]+o,np.c_[rim,rim+o,nx+o],np.c_[rim,nx+o,nx]],process=False); trimesh.repair.fix_normals(tm); np.savez_compressed('out/skin/ear.npz',v=np.asarray(tm.vertices,np.float32),f=np.asarray(tm.faces,np.int32))
c=curve([P(1688,470,0),P(1689,540,0),P(1690,620,0),P(1688,700,0),P(1684,745,0)],60); s=np.linspace(0,1,60); r=np.interp(s,[0,.2,.55,.85,1],[.013,.020,.034,.026,.004]); v,f=sweep(c,r,r*.9,np.tile([0,1,0.],(60,1)),26,2.); np.savez_compressed('out/skin/tail_switch.npz',v=v.astype(np.float32),f=f.astype(np.int32))
