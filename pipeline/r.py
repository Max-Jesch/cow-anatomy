import json,subprocess,tempfile,os
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../tools/Blender.app/Contents/MacOS/Blender')
V={'left':[0,1,0],'right':[0,-1,0],'front':[1,0,0],'rear':[-1,0,0],'top':[0,0,1],'bottom':[0,0,-1],'q':[.8,.9,.45],'qr':[-.8,.9,.45]}
def render(items,out,views=('left',),size=(1600,1000),**k):
    vs=[dict(name=v,dir=V[v],**k.pop('vk',{}).get(v,{})) if isinstance(v,str) else v for v in views] if 'vk' not in k else [dict(name=v,dir=V[v],**k['vk'].get(v,{})) if isinstance(v,str) else v for v in views]
    k.pop('vk',None)
    j=dict(items=items,out=os.path.abspath(out),views=vs,size=list(size),**k); p=tempfile.mktemp('.json'); json.dump(j,open(p,'w'))
    r=subprocess.run([B,'-b','-P',os.path.join(os.path.dirname(os.path.abspath(__file__)),'render.py'),'--',p],capture_output=True,text=True)
    if 'Error' in r.stdout+r.stderr or 'Traceback' in r.stderr+r.stdout: print((r.stdout+r.stderr)[-1500:])
