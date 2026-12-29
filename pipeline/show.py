import sys,json,glob,os,numpy as np,cv2; sys.path.insert(0,'pipeline'); from r import render; from geom import *
def items(sel=lambda n:True,mirror=True,d='out/bones'):
    M=json.load(open('out/skel_meta.json')); I=[]
    for f in sorted(glob.glob(d+'/*.npz')):
        n=os.path.basename(f)[:-4]; m=M.get(n,{}); 
        if not sel(n): continue
        s=m.get('source',''); c=[.93,.88,.74] if 'Bos' in s else [.86,.80,.92] if 'Bubalus' in s else [.78,.90,.80] if 'deer' in s else [.70,.80,.90] if m.get('tissue')=='cartilage' else [.92,.80,.70]
        I.append(dict(file=os.path.abspath(f),color=c)); 
        if mirror and not m.get('sym'): I.append(dict(file=os.path.abspath(f),color=c,mirror=True))
    return I
PLATE=dict(center=[(900-896)*K,0,(1065-573)*K],span=1792*K)
def overlay(I,out,plate='refs/rind/T3c.png',alpha=.55,name='left'):
    render(I,out,('left',),(1792,1146),vk=dict(left=PLATE)); a=cv2.imread(out+'_left.png').astype(float); b=cv2.resize(cv2.imread(plate),(1792,1146)).astype(float); m=(a.min(2)<250)[...,None]; cv2.imwrite(out+'_ov.png',np.where(m,a*alpha+b*(1-alpha),b))
if __name__=='__main__':
    I=items(); overlay(items(mirror=False),'refs/sk')
    render(I,'refs/sk',('front','rear','q','top'),(1400,1000))
