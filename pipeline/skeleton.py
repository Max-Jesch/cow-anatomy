"""Assemble the skeleton in metres from scans (shape) and the 1898 plate (layout). Writes out/skel/<bone>.npz for left+midline and meta."""
import numpy as np,json,os,sys; sys.path.insert(0,'pipeline')
from geom import *
OUT={}; META={}
def add(n,v,f,src,**k): OUT[n]=(np.asarray(v,float),np.asarray(f)); META[n]=dict(source=src,**k)
U=lambda k:(lambda d:(d['v'].astype(float),d['f']))(np.load(f'out/uni/{k}.npz'))
NN=lambda k:(lambda d:(d['v'].astype(float),d['f']))(np.load(f'out/sym/n_{k}.npz'))
BB=lambda *ids:[(lambda d:(d['v'].astype(float),d['f']))(np.load(f'out/bessie/Skeletal__bone__{i:03d}.npz')) for i in ids]
S_BOS='Bos taurus scan'; S_BUB='Bubalus bubalis scan, fitted to cattle proportions'; S_DEER='deer scan, warped to cattle proportions'; S_GB='Google Body cow (Leo White, Apache-2.0), refitted'; S_MOD='modelled from 1898 plate and Sisson 1914'
# ---------- vertebral column ----------
DISC=np.array([(309,221),(350,238),(390,270),(420,296),(449,318),(480,338),(510,354),(544,369),(584,361),(625,349),(664,335),(702,320),(743,304),(786,289),(829,276),(872,267),(917,259),(962,251),(1004,244),(1043,238),(1079,233),(1117,229),(1158,224),(1198,220),(1239,217.5),(1281,216.5),(1322,216)],float)
LV=['C1','C2','C3','C4','C5','C6','C7']+[f'T{i}' for i in range(1,14)]+[f'L{i}' for i in range(1,7)]
TIP={'C2':(382,199),'C3':(418,228),'C4':(452,251),'C5':(473,268),'C6':(497,270),'C7':(553,229),'T1':(605,172),'T2':(677,149),'T3':(722,144),'T4':(762,145),'T5':(807,152),'T6':(851,155),'T7':(893,155),'T8':(935,159),'T9':(972,158),'T10':(1009,161),'T11':(1026,162),'T12':(1042,163),'T13':(1063,161),'L1':(1097,160),'L2':(1139,159),'L3':(1179,157),'L4':(1218,153),'L5':(1258,147),'L6':(1301,142)}
# neutral landmarks: A cranial body centre, B caudal body centre, h0 start of spine warp (unit height above axis), tip
LM={'c1':((.33,.28),(-.30,.24),9,None),'c2':((.36,.17),(-.42,.15),.33,(-.32,.73)),'c3':((.36,.33),(-.42,.29),.36,(.25,.81)),'c4':((.38,.46),(-.30,.30),.36,(.10,.87)),'c5':((.36,.40),(-.42,.37),.36,(.23,.86)),'c67':((.36,.29),(-.36,.27),.36,(.38,.88)),'ta':((.42,.14),(.12,.12),.26,(-.38,.95)),'tb':((.25,.17),(-.15,.20),.24,(-.15,.98)),'l':((.155,.105),(-.12,.10),.9,None)}
SPEC={ # base, sz (m/unit height), span (half width target m), unit half width, body half width target, unit body half width
'C1':('c1',.150,.080,.5,None,None),'C2':('c2',.145,.052,.30,None,None),'C3':('c3',.138,.068,.40,None,None),'C4':('c4',.138,.070,.40,None,None),'C5':('c5',.138,.074,.47,None,None),'C6':('c67',.142,.078,.41,None,None),'C7':('c67',.150,.078,.41,None,None)}
for i,(w) in enumerate((.062,.057,.052,.048,.045,.043,.042,.041),1): SPEC[f'T{i}']=('ta',.172,w,.335,.026,.17)
for i in range(9,14): SPEC[f'T{i}']=('tb',.138,.042,.245,.026,.18)
for i,w in enumerate((.118,.148,.166,.174,.170,.138),1): SPEC[f'L{i}']=('l',.228,w,.48,.0275,.115)
def vertebra(name,i):
    base,sz,span,uw,bw,ubw=SPEC[name]; v,f=NN(base); A,B,h0,tip=LM[base]; A,B=np.array(A),np.array(B)
    d0,d1=DISC[i],DISC[i+1]; TA,TB=P(*d0)[[0,2]],P(*d1)[[0,2]]; gap=.93 if name[0]!='C' else .97; m=(TA+TB)/2; TA,TB=m+(TA-m)*gap,m+(TB-m)*gap
    if name=='C7': pass
    if name=='C2': TA=TA+(TA-TB)*.05
    e=(A-B)/np.linalg.norm(A-B); n=np.array([-e[1],e[0]]); te=(TA-TB)/np.linalg.norm(TA-TB); tn=np.array([-te[1],te[0]]); mid=(A+B)/2; tm=(TA+TB)/2; sl=np.linalg.norm(TA-TB)/np.linalg.norm(A-B)
    p=v[:,[0,2]]-mid; a=p@e; h=p@n; a1=a*sl; h1=h*sz
    if name[0] in 'T' : # vertebral processes must not be squeezed along the axis more than the body
        pass
    if tip is not None and name in TIP:
        t0=np.array(tip)-mid; ta_,th=t0@e*sl,(t0@n-h0)*sz; T=P(*TIP[name])[[0,2]]-tm; Ta,Th=T@te,T@tn; t=np.clip((h-h0)/(t0@n-h0),0,1.2); hi=h>h0
        h1=np.where(hi,h0*sz+t*(Th-h0*sz),h1); k=t*t*(3-2*np.clip(t,0,1)) if name[0]=='C' else t
        if name[0]=='T' or name=='C7': t=np.minimum(t,.16+.0*t); k=t; h1=np.where(hi,h0*sz+t*(Th-h0*sz),h1)
        a1=np.where(hi,a1+k*(Ta-ta_),a1)
    if name=='C7': h1=np.maximum(h1,-.030)
    y=v[:,1]; ay=abs(y)
    if bw: s0=bw/ubw; y1=np.where(ay<ubw,ay*s0,bw+(ay-ubw)*(span-bw)/(uw-ubw))
    else: y1=ay*span/uw
    q=tm+a1[:,None]*te+h1[:,None]*tn; V=np.c_[q[:,0],np.sign(y)*y1,q[:,1]]; return V,f,(tm,te,tn)
FR={}
for i,n in enumerate(LV):
    V,f,fr=vertebra(n,i); FR[n]=fr; src=S_BOS if n[0]=='L' else S_DEER; add(n,V,f,src,group='axial',sym=True)
    if n[0]=='L': # spinous process, broad plate
        tm,te,tn=fr; T=P(*TIP[n])[[0,2]]; b=tm+tn*.040-te*.004; c=np.array([b+(T-b)*t for t in np.linspace(0,1,14)]); C=np.c_[c[:,0],np.zeros(14),c[:,1]]; s=np.linspace(0,1,14); w=np.interp(s,[0,.25,.6,.9,1],[.024,.019,.0185,.022,.0205]); th=np.interp(s,[0,.2,.7,.92,1],[.007,.0042,.0036,.0062,.0045]); v2,f2=sweep(C,w,th,np.tile([te[0],0,te[1]],(14,1)),20,3.2); add(n+'_spine',v2,f2,S_MOD,group='axial',merge=n,sym=True)
SPW={'C7':(.015,.012,.0105),'T1':(.021,.0185,.0165),'T2':(.022,.019,.018),'T3':(.021,.0185,.0175),'T4':(.020,.018,.017),'T5':(.019,.0175,.0165),'T6':(.018,.017,.016),'T7':(.017,.0165,.0155),'T8':(.016,.0155,.015),'T9':(.015,.0145,.014),'T10':(.0145,.0135,.013),'T11':(.014,.0125,.012),'T12':(.0145,.0135,.013),'T13':(.016,.0155,.0155)}
for n,(w0,w1,w2) in SPW.items():
    tm,te,tn=FR[n]; T=P(*TIP[n])[[0,2]]; b=tm+tn*(.050 if n in('C7','T1','T2','T3','T4','T5','T6','T7','T8') else .041)-te*(.012 if n!='C7' else .0); m=20; s=np.linspace(0,1,m); D=T-b; bow=np.array([-D[1],D[0]])*(-.035 if n not in('C7','T1','T12','T13') else 0); c=np.array([b+D*t+bow*4*t*(1-t) for t in s]); C=np.c_[c[:,0],np.zeros(m),c[:,1]]; w=np.interp(s,[0,.3,.85,.96,1],[w0,w1,w2,w2*1.05,w2*.82]); th=np.interp(s,[0,.15,.6,.88,.97,1],[.0085,.0050,.0042,.0062,.0072,.0045]); tg=np.gradient(c,axis=0); W=np.c_[tg[:,1],np.zeros(m),-tg[:,0]]
    v2,f2=sweep(C,w,th,W,22,2.7); add(n+'_spine',v2,f2,S_MOD,group='axial',merge=n,sym=True)
# sacrum
v,f=NN('sac'); A,B=np.array((.49,.07)),np.array((-.36,.36)); TA,TB=P(1324,216)[[0,2]],P(1497,133)[[0,2]]; e=(A-B)/np.linalg.norm(A-B); n=np.array([-e[1],e[0]]); te=(TA-TB)/np.linalg.norm(TA-TB); tn=np.array([-te[1],te[0]]); p=v[:,[0,2]]-A; q=TA+(p@e)[:,None]*te*np.linalg.norm(TA-TB)/np.linalg.norm(A-B)+(p@n)[:,None]*tn*.285
add('sacrum',np.c_[q[:,0],v[:,1]*.275,q[:,1]],f,S_DEER,group='axial',sym=True)
# caudal vertebrae
TAIL=np.array([(1497,133),(1527,122),(1561,116),(1595,117),(1628,126),(1650,144),(1664,166),(1674,192),(1681,222),(1685,254),(1687,286),(1688,318),(1688,350),(1688,381),(1687,411),(1687,440),(1686,467),(1685,490),(1685,508)],float)
cb={0:87,1:80,2:74,3:72}
for i in range(18):
    a,b=P(*TAIL[i])[[0,2]],P(*TAIL[i+1])[[0,2]]; m=(a+b)/2; a,b=m+(a-m)*.93,m+(b-m)*.93; L=np.linalg.norm(a-b); r=np.interp(i,[0,3,8,17],[.017,.015,.010,.0035]); s=np.linspace(0,1,15); C=np.c_[a[0]+(b[0]-a[0])*s,np.zeros(15),a[1]+(b[1]-a[1])*s]; w=r*np.interp(s,[0,.08,.45,.92,1],[.86,1,.68,1,.86]); d=unit(np.r_[(b-a)[0],0,(b-a)[1]]); nn=np.cross(d,[0,1,0]); nn=nn if (nn[2]>0 if i<5 else nn[0]<0) else -nn
    v1,f1=sweep(C,w,w*.92,np.tile([0,1,0.],(15,1)),20,2.1); add(f'Ca{i+1}',v1,f1,S_MOD,group='axial',sym=True)
    if i<6:
        k=1-i/6.5; c0=C[7]; sp=np.array([c0+nn*(r*.5+t*(.034*k+.006)) for t in np.linspace(0,1,8)]); v2,f2=sweep(sp,np.linspace(.013,.011,8)*(.6+.4*k),np.full(8,.0032),np.tile(d,(8,1)),14,3); add(f'Ca{i+1}_sp',v2,f2,S_MOD,merge=f'Ca{i+1}',group='axial',sym=True)
        tp=np.array([c0+np.array([0,1,0])*(r*.6+t*(.030*k+.004)) for t in np.linspace(0,1,8)]); v3,f3=sweep(tp,np.linspace(.012,.007,8)*(.6+.4*k),np.full(8,.0032),np.tile(d,(8,1)),14,3); 
        for sg in (1,-1): add(f'Ca{i+1}_tp{sg}',v3*[1,sg,1],f3 if sg>0 else f3[:,::-1],S_MOD,merge=f'Ca{i+1}',group='axial',sym=True)
# ---------- ribs, cartilages, sternum ----------
RIB={1:[(547,348),(552,400),(560,460),(568,520),(573,561)],2:[(586,338),(594,390),(603,460),(609,530),(612,588)],3:[(628,318),(636,370),(645,450),(651,530),(656,600)],4:[(665,300),(674,350),(688,440),(702,530),(713,606)],5:[(702,284),(713,335),(734,430),(757,520),(777,607)],6:[(742,267),(757,315),(784,410),(812,510),(838,606)],7:[(785,253),(803,295),(833,372),(862,455),(887,530),(907,598)],8:[(832,243),(856,285),(890,352),(918,425),(942,505),(961,581)],9:[(869,236),(899,272),(935,335),(966,410),(993,495),(1015,567)],10:[(918,228),(953,263),(990,320),(1022,390),(1047,465),(1067,544)],11:[(962,222),(1004,256),(1045,312),(1077,378),(1101,450),(1118,518)],12:[(1003,219),(1050,247),(1095,296),(1128,355),(1152,420),(1168,483)],13:[(1048,217),(1097,238),(1137,275),(1170,325),(1193,380),(1205,441)]}
YM={1:.068,2:.083,3:.098,4:.114,5:.133,6:.156,7:.181,8:.206,9:.229,10:.248,11:.262,12:.270,13:.271}; YE={1:.042,2:.062,3:.078,4:.092,5:.108,6:.130,7:.154,8:.180,9:.206,10:.229,11:.247,12:.258,13:.260}
WMID={1:.036,2:.036,3:.038,4:.040,5:.042,6:.044,7:.043,8:.042,9:.041,10:.040,11:.037,12:.033,13:.028}; WEND={1:.052,2:.044,3:.044,4:.047,5:.052,6:.054,7:.056,8:.056,9:.054,10:.050,11:.045,12:.040,13:.032}
def ribcurve(i,n=70):
    px=np.array(RIB[i],float); c=curve(np.c_[px,np.zeros(len(px))],n)[:,:2]; s=np.linspace(0,1,n); ym,ye=YM[i],YE[i]; sm=np.interp(i,[1,13],[.62,.60])
    y=PchipInterpolator([0,.05,.13,.30,sm,.85,1],[.024,.044,.40*ym+.022,.80*ym+.006,ym,ym*.96+.0*ye,ye])(s); return np.array([P(a[0],a[1],b) for a,b in zip(c,y)])
RC={}
for i in RIB:
    c=ribcurve(i); RC[i]=c; s=np.linspace(0,1,len(c)); w=PchipInterpolator([0,.04,.10,.16,.30,.6,.93,1],[.011,.0085,.0120,.0125,.40*WMID[i],.5*WMID[i],.5*WEND[i],.47*WEND[i]])(s); th=PchipInterpolator([0,.04,.12,.3,.7,1],[.0105,.0085,.0105,.0072,.0062,.0068])(s)*(1 if i<11 else .88)
    T=np.gradient(c,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]; mid=np.array([0,0,c[:,2].mean()]); out=np.c_[np.zeros(len(c)),c[:,1],np.zeros(len(c))]+np.c_[np.zeros(len(c)),np.zeros(len(c)),(c[:,2]-c[:,2].min()-.45*np.ptp(c[:,2]))*.55]; W=np.cross(T,out)
    v,f=sweep(c,w,th,W,24,2.8); add(f'rib{i}',v,f,S_MOD,group='thorax')
    # head and tubercle
    import trimesh; h=trimesh.creation.icosphere(3,.0125); add(f'rib{i}_head',h.vertices*[1,1.1,.95]+c[0]+[0,-.004,0],h.faces,S_MOD,merge=f'rib{i}'); k=int(.115*len(c)); g=trimesh.creation.icosphere(3,.0095); add(f'rib{i}_tub',g.vertices+c[k]+np.array([.002,-.001,.009]),g.faces,S_MOD,merge=f'rib{i}')
CART={1:[(574,564,None),(575,590,.030)],2:[(612,590,None),(604,620,.05),(594,641,.024)],3:[(656,602,None),(650,628,.066),(640,648,.026)],4:[(713,608,None),(705,635,.080),(689,651,.028)],5:[(777,609,None),(765,634,.095),(738,652,.030)],6:[(838,608,None),(822,632,.110),(787,653,.032)],7:[(907,600,None),(886,625,.125),(835,653,.032)],8:[(961,583,None),(935,612,.145),(862,652,.030)],9:[(1015,569,None),(985,602,.165),(893,645,.050)],10:[(1067,546,None),(1040,582,.190),(940,632,.085)],11:[(1118,520,None),(1092,562,.215),(985,617,.115)],12:[(1168,485,None),(1141,535,.238),(1035,603,.150)],13:[(1205,443,None),(1192,492,.250),(1120,560,.200)]}
for i,c in CART.items():
    pts=[P(a,b,RC[i][-1,1] if y is None else y) for a,b,y in c]; pts[0]=RC[i][-1]-unit(RC[i][-1]-RC[i][-3])*.004; q=curve(pts,30); s=np.linspace(0,1,30); w0=.45*WEND[i]; w=np.interp(s,[0,.15,.6,1],[w0,w0*.86,.0135 if i>6 else .015,.0115 if i>8 else .014]); th=np.interp(s,[0,.5,1],[.0075,.0085,.0085]); W=np.cross(np.gradient(q,axis=0),np.c_[np.zeros(30),q[:,1],np.zeros(30)-.02]); v,f=sweep(q,w,th,W,20,2.3); add(f'costal_cart{i}',v,f,S_MOD,group='thorax',tissue='cartilage')
ST=[(566,574,598),(594,628,652),(640,634,660),(689,638,662),(738,640,663),(787,642,664),(836,644,664),(876,645,662),(908,646,658)]
SW=[.016,.026,.032,.040,.048,.054,.058,.054,.034]
for i in range(7):
    s=np.linspace(0,1,16); a,b=ST[i],ST[i+1]; g=.05 if i else .0; e0,e1=(g,1-.05); t=e0+(e1-e0)*s; C=np.array([P(a[0]+(b[0]-a[0])*x,((a[1]+a[2])/2)*(1-x)+((b[1]+b[2])/2)*x) for x in t]); hh=np.array([((a[2]-a[1])*(1-x)+(b[2]-b[1])*x)*K/2 for x in t])*np.interp(s,[0,.1,.5,.9,1],[.9,1,.86,1,.9]); w=np.interp(t,[0,1],[SW[i],SW[i+1]])*np.interp(s,[0,.1,.5,.9,1],[.92,1,.84,1,.92])
    v,f=sweep(C,w*(.62 if i==0 else .72),hh*(1.5 if i==0 else 1),np.tile([0,1,0.],(16,1)),24,2.6); add(f'sternebra{i+1}',v,f,S_MOD,group='thorax',sym=True)
q=curve([P(902,652),P(925,656),P(952,666)],20); s=np.linspace(0,1,20); v,f=sweep(q,np.interp(s,[0,.4,.8,1],[.018,.034,.040,.022]),np.interp(s,[0,1],[.005,.0025]),np.tile([0,1,0.],(20,1)),24,2.4); add('xiphoid_cart',v,f,S_MOD,group='thorax',tissue='cartilage',sym=True)
# ---------- forelimb ----------
def bone(name,key,A,B,TA,d,s,src,**k):
    v,f=U(key); V,M=place(v,A,B,TA,d,s,**{x:k.pop(x) for x in ('yref','srcy','aniso') if x in k}); add(name,V,f,src,group=k.pop('group','limb'),**k); return M
sh=P(604,466,.186); 
Gu,Cu=(.235,.16,-.47),(-.095+.0,-.17,.40)   # glenoid, mid dorsal border
bone('scapula','scapula_bub',Gu,(-.02,-.13,.45),sh+[0,-.002,.012],P(700,192,.098)-P(604,452,.186),.445,S_BUB,yref=(0,1,.0))
MH=bone('humerus','humerus_bos',(.25,-.02,.28),(-.33,.03,-.27),sh,P(702,589,.186)-sh,.288,S_BOS); elbow=MH((-.33,.03,-.27))
MR=bone('radius_ulna','radulna_bos',(.12,-.02,.255),(.13,-.02,-.475),elbow,np.array([.003,.0,-1]),.415,S_BOS); rd=MR((.13,-.02,-.475))
mct=rd+[-.002,.0,-.049]; MM=bone('metacarpus','mc_bub',(-.01,0,.485),(.0,0,-.40),mct,np.array([.0,.004,-1]),.212,S_BUB,aniso=(1.08,1.04)); fet=MM((0,0,-.40))
v,f=BB(146)[0]; c=(v.min(0)+v.max(0))/2; e=np.ptp(v,axis=0); 
TARS={}
def digits(fet,px,ang,s=1.):
    for sg,nm in ((1,'lat'),(-1,'med')):
        y0=np.array([0,sg*.0225,0]); a=np.radians(ang[0]); d1=np.array([np.cos(a),sg*.05,-np.sin(a)]); v,f=U('p1_bub'); 
        if sg<0: v=v*[1,-1,1]; f=f[:,::-1]
        # p1: proximal joint (.02,.0,.44)  distal condyle centre (.17,.02,-.36)
        V,M=place(v,(.0,-.03*sg,.62),(.18,.06*sg,-.33),fet+y0,d1,.076*s); add(f'{px}_P1_{nm}',V,f,S_BUB,group='limb'); j=M((.18,.06*sg,-.33))
        v,f=U('p2_bub'); v=v*[1,-1,-1]
        if sg<0: v=v*[1,-1,1]; f=f[:,::-1]
        a=np.radians(ang[1]); d2=np.array([np.cos(a),sg*.03,-np.sin(a)]); V,M=place(v,(-.60,0,.10),(.27,0,-.05),j,d2,.052*s); add(f'{px}_P2_{nm}',V,f,S_BUB,group='limb'); j2=M((.27,0,-.05))
        v,f=U('p3_bub'); v=v*[-1,1,-1]
        if sg>0: v=v*[1,-1,1]; f=f[:,::-1]
        # keep sole near horizontal
        V=(v-np.array([-.33,0,.12]))*.090*s; V=V@Rn.from_euler('y',ang[2],degrees=True).as_matrix().T+j2; add(f'{px}_P3_{nm}',V,f,S_BUB,group='limb')
        # proximal sesamoids (pair) and navicular
        import trimesh
        for k,dy in ((1,.0085),(2,-.0085)):
            g=trimesh.creation.icosphere(3,1); add(f'{px}_sesamoid{k}_{nm}',(g.vertices*[.0085,.0075,.0145])@Rn.from_euler('y',-15,degrees=True).as_matrix().T+fet+y0+[-.026,dy,-.004],g.faces,S_MOD,group='limb')
        g=trimesh.creation.icosphere(3,1); add(f'{px}_navicular_{nm}',(g.vertices*[.0055,.013,.0075])+j2+[-.018,0,-.004],g.faces,S_MOD,group='limb')
digits(fet,'fore',(56,58,2))
print('fore fetlock z',fet[2].round(3),'elbow',elbow.round(3),'carpus',rd.round(3))
# ---------- hindlimb ----------
hip=P(1503,274,.135)
SRC=np.array([(.47,.25,.05),(.27,-.09,.28),(-.02,.01,-.20),(-.35,.15,.0),(-.07,-.27,-.26),(-.42,-.17,-.08),(-.48,-.05,-.04)]); TGT=np.array([P(1289,187,.250),P(1352,138,.043),hip,P(1606,212,.182),P(1490,318,.004),P(1592,272,.004),P(1640,212,.090)]); wt=np.array([2,2,3,1.5,2,2,1.])
def simfit(a,b,w):
    w=w/w.sum(); ma,mb=(w[:,None]*a).sum(0),(w[:,None]*b).sum(0); H=((a-ma)*w[:,None]).T@(b-mb); Us,D,Vt=np.linalg.svd(H); s=np.array([1,1,np.sign(np.linalg.det(Vt.T@Us.T))]); R=Vt.T@np.diag(s)@Us.T; c=(D*s).sum()/(w*((a-ma)**2).sum(1)).sum(); return c,R,mb-c*R@ma
c,R,t=simfit(SRC,TGT,wt); r0=TGT-(c*SRC@R.T+t); print('pelvis fit scale %.3f residual mm'%c,(np.linalg.norm(r0,axis=1)*1000).round(0))
v,f=U('pelvis_bub'); V=c*v@R.T+t; S1=c*SRC@R.T+t
# smooth RBF correction of the residual
from scipy.interpolate import RBFInterpolator
V=V+RBFInterpolator(S1,r0,kernel='thin_plate_spline',smoothing=1e-4)(V); add('os_coxae',V,f,S_BUB,group='limb')
MF=bone('femur','femur_bos',(-.06,-.17,.42),(.0,.04,-.385),hip,P(1472,476,.192)-hip,.405,S_BOS); stif=MF((.0,.04,-.385)); 
tp=stif+np.array([-.012,.0,-.040]); L=.370*.95; fz=.151
lo,hi=-60,-20
for _ in range(40):  # solve the tibia angle so that the hoof reaches the ground
    mid=(lo+hi)/2; d=np.array([np.sin(np.radians(mid)),-.02,-np.cos(np.radians(mid))]); z=tp[2]-.370*.945*np.cos(np.radians(mid))-.099-.248*.895*.995
    if z>fz: lo=mid
    else: hi=mid
print('tibia angle',round(mid,1)); d=np.array([np.sin(np.radians(mid)),-.02,-np.cos(np.radians(mid))])
MT_=bone('tibia','tibia_bub',(.19,.02,.43),(-.245,-.05,-.42),tp,d,.370,S_BUB); hk=MT_((-.245,-.05,-.42))
mtt=hk+[-.012,.002,-.099]; MQ=bone('metatarsus','mt_bub',(-.05,-.01,.48),(.07,0,-.415),mtt,np.array([-.03,.0,-1]),.248,S_BUB,aniso=(1.05,1.05)); feth=MQ((.07,0,-.415)); digits(feth,'hind',(56,58,2),1.0)
print('hip',hip.round(3),'stifle',stif.round(3),'hock',hk.round(3),'MT top',mtt.round(3),'fetlock',feth.round(3))
# ---------- tarsus, carpus, patella, scapular cartilage, skull ----------
import trimesh
v,f=U('talus_deer'); v=np.c_[-v[:,2],-v[:,1],v[:,0]]; f=f[:,::-1]; add('talus',v*[.068,.070,.068]+hk+[-.001,-.002,-.036],f,S_DEER,group='limb')
v,f=U('centrotarsale_bub'); add('centrotarsale',v*[.060,.066,.050]+hk+[-.010,-.001,-.0785],f,S_BUB,group='limb')
v,f=U('calcaneus_bub'); v=v@Rn.from_euler('x',-19.5,degrees=True).as_matrix().T; add('calcaneus',v*.137+hk+[-.034,.014,.030],f,S_BUB,group='limb')
def pebble(n,c,sz,p=3.,rot=None,merge=None):
    g=trimesh.creation.icosphere(4,1); q=g.vertices; q=q/(np.abs(q)**p).sum(1)[:,None]**(1/p)*np.array(sz)/2
    if rot is not None: q=q@Rn.from_euler('xyz',rot,degrees=True).as_matrix().T
    add(n,q+np.asarray(c),g.faces,S_MOD,group='limb',**({'merge':merge} if merge else {}))
pebble('tarsal_2_3',mtt+[.004,-.012,.0085],(.040,.034,.013)); pebble('tarsal_1',mtt+[-.020,-.020,.009],(.013,.012,.015)); pebble('malleolar',hk+[-.006,.031,-.012],(.030,.012,.026),2.6)
cw=(rd+mct)/2+[0,0,.0]; ztop=rd[2]-.006; zb=mct[2]+.001; zm=(ztop+zb)/2-.001
pebble('carpal_radial',[cw[0]+.002,cw[1]-.021,(ztop+zm)/2],(.044,.024,.0255)); pebble('carpal_intermediate',[cw[0]+.001,cw[1]+.0035,(ztop+zm)/2+.0005],(.043,.0225,.0255)); pebble('carpal_ulnar',[cw[0]-.004,cw[1]+.0255,(ztop+zm)/2-.001],(.036,.019,.0300)); pebble('carpal_accessory',[cw[0]-.036,cw[1]+.022,(ztop+zm)/2-.002],(.032,.016,.029),2.5)
pebble('carpal_2_3',[cw[0]+.001,cw[1]-.0135,(zm+zb)/2-.0005],(.042,.0365,.0205)); pebble('carpal_4',[cw[0]-.001,cw[1]+.020,(zm+zb)/2-.0005],(.038,.0285,.0205))
v,f=BB(88)[0]; c0=(v.min(0)+v.max(0))/2; add('patella',(v-c0)/np.ptp(v,axis=0)*[.050,.058,.072]+P(1407,466,.192),f,S_GB,group='limb')
# scapular cartilage: strip continuing the blade beyond the dorsal border
vs,fs_=OUT['scapula']; bx=np.array([P(648,160)[0],P(700,158)[0],P(745,190)[0],P(785,232)[0]]); m=26; u=np.linspace(0,1,m); px=np.interp(u,[0,1],[644,788]); top=[]
for q in px:
    x=P(q,0)[0]; w=vs[abs(vs[:,0]-x)<.006]; top.append(w[w[:,2]>np.quantile(w[:,2],.985)].mean(0) if len(w) else [np.nan]*3)
top=np.array(top); 
from scipy.ndimage import gaussian_filter1d
ok=~np.isnan(top[:,0]); top=np.c_[tuple(np.interp(u,u[ok],top[ok,i]) for i in range(3))]; top=gaussian_filter1d(top,1.6,axis=0,mode='nearest')
n_=np.array([-.32,-.20,.92]); nb=unit(n_); H=.052*np.sin(np.pi*np.clip(u*.93+.05,0,1))**.55; rows=[]
for k,t in enumerate(np.linspace(-.22,1,12)): dirv=np.array([unit([-.05-.75*uu,-.10,1-.35*uu]) for uu in u]); rows.append(top+dirv*(H*t)[:,None]-np.array([0,.0,0]))
G=np.array(rows); nr=len(G); T_=.0045*np.interp(np.linspace(0,1,nr),[0,.2,1],[.9,1.2,.6]); yv=np.array([.05,1,.1]); A1=G+T_[:,None,None]*yv; B1=G-T_[:,None,None]*yv; V=np.r_[A1.reshape(-1,3),B1.reshape(-1,3)]; F=[]; idx=lambda i,j,b=0:i*m+j+b*nr*m
for i in range(nr-1):
    for j in range(m-1):
        a,b,c,d=idx(i,j),idx(i,j+1),idx(i+1,j+1),idx(i+1,j); F+=[(a,c,b),(a,d,c)]; o=nr*m; F+=[(a+o,b+o,c+o),(a+o,c+o,d+o)]
for i in range(nr-1):
    for j in (0,m-1): a,d=idx(i,j),idx(i+1,j); o=nr*m; F+=[(a,a+o,d+o),(a,d+o,d)] if j==0 else [(a,d+o,a+o),(a,d,d+o)]
for j in range(m-1):
    for i in (0,nr-1): a,b=idx(i,j),idx(i,j+1); o=nr*m; F+=[(a,b,b+o),(a,b+o,a+o)] if i==0 else [(a,b+o,b),(a,a+o,b+o)]
_tm=trimesh.Trimesh(V,np.array(F),process=False); trimesh.repair.fix_normals(_tm); add('scapula_cart',np.asarray(_tm.vertices),np.asarray(_tm.faces) if _tm.volume>0 else np.asarray(_tm.faces)[:,::-1],S_MOD,group='limb',tissue='cartilage')
rot=lambda p,c,deg:(lambda a:np.c_[c[0]+(p[:,0]-c[0])*np.cos(a)-(p[:,2]-c[2])*np.sin(a),p[:,1],c[2]+(p[:,0]-c[0])*np.sin(a)+(p[:,2]-c[2])*np.cos(a)])(np.radians(deg))
a,b=np.load('out/uni/skull.npz'),np.load('out/uni/jaw.npz'); vs=a['v'].astype(float); vj=b['v'].astype(float); jc=np.array([-.06,0,.27])*.6; fc=np.array([-.145,0,.150])*.6
vj=rot(vj,jc,5.); vj=vj-[0,(np.quantile(vj[:,1],.01)+np.quantile(vj[:,1],.99))/2,0]-jc+fc; occ=np.array([-.205,0,.245])*.6; HEAD=6.; tgt=P(303,220); M=lambda q:rot(q,occ,HEAD)-occ+tgt
add('skull',M(vs),a['f'],S_BOS,group='head',sym=True); add('mandible',M(vj),b['f'],S_BOS,group='head',sym=True)
LMK={k:M(np.array([p])*.6)[0].tolist() for k,p in dict(poll=(-.05,0,.37),nasal_tip=(.27,0,-.22),incisive=(.23,0,-.40),orbit=(.06,.17,.04),tmj=(-.145,.13,.15),occiput=(-.205,0,.245)).items()}; json.dump(LMK,open('out/head_lm.json','w'))
J=dict(shoulder=sh,elbow=elbow,carpus=rd,mc_top=mct,fetlock_f=fet,hip=hip,stifle=stif,tib_top=tp,hock=hk,mt_top=mtt,fetlock_h=feth); json.dump({k:list(map(float,v)) for k,v in J.items()},open('out/joints.json','w'))
if __name__=='__main__':
    os.makedirs('out/skel',exist_ok=True)
    for fn in os.listdir('out/skel'): os.remove('out/skel/'+fn)
    for n,(v,f) in OUT.items(): np.savez_compressed(f'out/skel/{n}.npz',v=v.astype(np.float32),f=f.astype(np.int32))
    json.dump(META,open('out/skel_meta.json','w'),indent=0); print(len(OUT),'pieces')
