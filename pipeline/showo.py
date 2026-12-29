import sys; sys.path.insert(0,'pipeline'); from show import *
OC={'arter':[.80,.12,.12],'vein':[.22,.28,.62],'heart':[.62,.16,.14],'diaphragm':[.72,.35,.32],'trachea':[.85,.87,.82],'bronch':[.85,.87,.82],'lung':[.90,.62,.62],'oesophagus':[.80,.55,.50],'aorta':[.80,.12,.12],'truncus':[.80,.12,.12],'v_cava':[.25,.30,.62],'rumen':[.78,.68,.52],'reticulum':[.72,.60,.42],'omasum':[.66,.52,.40],'abomasum':[.84,.60,.54],'liver':[.46,.16,.13],'spleen':[.42,.20,.30],'kidney':[.50,.17,.14],'caecum':[.62,.62,.48],'colon':[.66,.60,.46],'duodenum':[.88,.64,.56],'jejunum':[.90,.66,.60],'ileum':[.9,.66,.6],'uterus':[.86,.56,.58],'bladder':[.88,.80,.62]}
def ocol(n):
    for k,c in OC.items():
        if n.startswith(k): return c
    return [.8,.75,.7]
def oitems(d,sel=lambda n:True): return [dict(file=os.path.abspath(f),color=ocol(os.path.basename(f)[:-4])) for f in sorted(glob.glob(d+'/*.npz')) if sel(os.path.basename(f)[:-4])]
if __name__=='__main__':
    d=sys.argv[1]; I=oitems(d,lambda n:n!='diaphragm'); B=items(lambda n:n.startswith(('T','L','sacrum','os_','stern','C','skull','mand')) ,mirror=True)
    vk={k:dict(center=[-.17,0,.82],span=1.75) for k in('left','right')}; render(I+B,'refs/or',('left','right'),(1500,900),vk=vk)
    a,b=cv2.imread('refs/or_left.png'),cv2.imread('refs/or_right.png'); cv2.imwrite('refs/or.png',np.vstack([a,b]))
