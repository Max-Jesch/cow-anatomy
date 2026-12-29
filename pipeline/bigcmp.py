import sys; sys.path.insert(0,'pipeline'); from r import render; import numpy as np,cv2,os,json
# side by side big workbench renders of single meshes: args out size cols view files...
out,size,views=sys.argv[1],int(sys.argv[2]),sys.argv[3].split(','); T=[]
from concurrent.futures import ThreadPoolExecutor
def one(f):
    n=f.split('/')[-1][:-4]; render([dict(file=os.path.abspath(f),color=[.9,.86,.74])],f'{os.environ["TMPDIR"]}/bc_{n}',views,(size,size)); row=[]
    for v in views: im=cv2.imread(f'{os.environ["TMPDIR"]}/bc_{n}_{v}.png'); cv2.putText(im,n+' '+v,(5,16),0,.5,(0,0,200),1); row.append(im)
    return np.hstack(row)
with ThreadPoolExecutor(4) as ex: T=list(ex.map(one,sys.argv[5:]))
c=int(sys.argv[4]); 
while len(T)%c: T.append(np.full_like(T[0],255))
cv2.imwrite(out,np.vstack([np.hstack(T[i:i+c]) for i in range(0,len(T),c)]))
