"""zoom.py page out x0 y0 x1 y1 scale step : crop in T3c pixel coords (170dpi, offset .07w,.13h) with a coordinate grid"""
import fitz,sys,cv2,numpy as np
pg,out=int(sys.argv[1]),sys.argv[2]; x0,y0,x1,y1=map(float,sys.argv[3:7]); S=float(sys.argv[7]); step=int(sys.argv[8])
d=fitz.open('sources/books/rind1898.pdf'); p=d[pg].get_pixmap(dpi=int(170*S)); a=np.frombuffer(p.samples,np.uint8).reshape(p.height,p.width,p.n)[...,:3][...,::-1].copy()
ox,oy=int(2083*.07),int(1662*.13)
c=a[int((oy+y0)*S):int((oy+y1)*S),int((ox+x0)*S):int((ox+x1)*S)].copy()
for v in range(int(np.ceil(x0/step)*step),int(x1),step):
    X=int((v-x0)*S); cv2.line(c,(X,0),(X,c.shape[0]),(200,120,0),1); cv2.putText(c,str(v),(X+2,12),0,.42,(0,0,220),1)
for v in range(int(np.ceil(y0/step)*step),int(y1),step):
    Y=int((v-y0)*S); cv2.line(c,(0,Y),(c.shape[1],Y),(200,120,0),1); cv2.putText(c,str(v),(2,Y-2),0,.42,(0,0,220),1)
cv2.imwrite(out,c)
