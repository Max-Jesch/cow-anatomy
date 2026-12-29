import sys; sys.path.insert(0,'pipeline'); from show import *
import colorsys
MM=[m['key'] for m in json.load(open('out/muscle_meta.json'))+json.load(open('out/drape_meta.json'))]
def mcol(k,distinct=False):
    if distinct: i=(MM.index(k)*0.381966)%1 if k in MM else .1; return list(colorsys.hsv_to_rgb(i,.45,.92))
    i=(sum(map(ord,k))%17)/17; return [.66+.08*i,.24+.10*i,.20+.07*i]
def mitems(d,sel=lambda n:True,mirror=False,distinct=True):
    I=[]
    for f in sorted(glob.glob(d+'/*.npz')):
        n=os.path.basename(f)[:-4]
        if sel(n): I.append(dict(file=os.path.abspath(f),color=mcol(n,distinct))); I+= [dict(I[-1],mirror=True)] if mirror else []
    return I
if __name__=='__main__':
    d=sys.argv[1]; T=mitems(d)+items(mirror=False); render(T,'refs/mu',('left','right','rear','front'),(1792,1146),vk=dict(left=PLATE))
