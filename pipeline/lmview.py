"""grid renders of assembled bones in plate-pixel coordinates. lmview.py out view(lat|med|cran|caud|top) x0 y0 x1 y1 scale step bones(glob,comma)"""
import sys,os,glob,fnmatch,numpy as np,cv2; sys.path.insert(0,'pipeline'); from r import render; from geom import *
def view(out,vw,a0,b0,a1,b1,S,step,pats,extra=[]):
    I=[]; 
    for f in sorted(glob.glob('out/bones/*.npz')):
        n=os.path.basename(f)[:-4]
        if any(fnmatch.fnmatch(n,p) for p in pats): I.append(dict(file=os.path.abspath(f),color=[.92,.88,.76]))
    I+=extra; w,h=int((a1-a0)*S),int((b1-b0)*S); ca,cb=(a0+a1)/2,(b0+b1)/2
    # lat/med: horizontal=plate px, vertical=plate py ; cran/caud/top: horizontal = Y in cm
    if vw in('lat','med'): c=P(ca,cb); span=(a1-a0)*K; d=[0,1,0] if vw=='lat' else [0,-1,0]
    elif vw in('cran','caud'): c=np.array([0,ca/100,(PY0-cb)*K]); span=(a1-a0)/100; h=int((b1-b0)*K/((a1-a0)/100)*w); d=[1,0,0] if vw=='cran' else [-1,0,0]
    render(I,'/tmp/lm_'+os.path.basename(out),(dict(name='v',dir=d,center=list(map(float,c)),span=float(span)),),(w,h)) if False else None
    t=os.path.join(os.environ.get('TMPDIR','/tmp'),'lm'); render(I,t,(dict(name='v',dir=d,center=list(map(float,c)),span=float(span)),),(w,h)); im=cv2.imread(t+'_v.png')
    sx=w/(a1-a0); sy=h/(b1-b0)
    for v in np.arange(np.ceil(a0/step)*step,a1,step):
        X=int((v-a0)*sx) if vw in('lat','cran') else int((a1-v)*sx); cv2.line(im,(X,0),(X,h),(230,190,140),1); cv2.putText(im,f'{v:g}',(X+1,10),0,.36,(0,0,220),1)
    ys=20 if vw in('cran','caud') else step
    for v in np.arange(np.ceil(b0/ys)*ys,b1,ys): Y=int((v-b0)*sy); cv2.line(im,(0,Y),(w,Y),(230,190,140),1); cv2.putText(im,f'{v:g}',(1,Y-1),0,.36,(0,0,220),1)
    cv2.imwrite(out,im)
if __name__=='__main__': a=sys.argv; view(a[1],a[2],*map(float,a[3:9]),a[9].split(','))
