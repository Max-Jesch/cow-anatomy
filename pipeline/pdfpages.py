import fitz,sys,os
src,out,dpi=sys.argv[1],sys.argv[2],int(sys.argv[3]); os.makedirs(out,exist_ok=True)
d=fitz.open(src); print(len(d),'pages')
rng=range(len(d)) if len(sys.argv)<5 else eval(sys.argv[4])
for i in rng: d[i].get_pixmap(dpi=dpi).save(f'{out}/p{i:03d}.png')
