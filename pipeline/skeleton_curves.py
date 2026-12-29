"""rib and cartilage curves re-used from the skeleton definition"""
import re,numpy as np
from geom import *
_s=open(__file__.replace('skeleton_curves','skeleton')).read(); _a=_s.index("RIB={"); _b=_s.index("RC={}"); exec(_s[_a:_b]); _c=re.search(r"^CART=.*$",_s,re.M).group(0); exec(_c)
def rib(i): return ribcurve(i)
def cart(i):
    r=ribcurve(i); pts=[P(a,b,r[-1,1] if y is None else y) for a,b,y in CART[i]]; pts[0]=r[-1]; return curve(pts,30)
