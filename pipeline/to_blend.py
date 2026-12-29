"""Blender: build the master scene from out/final, save .blend, export GLB, render. blender -b -P to_blend.py -- [save] [glb] [render name,name]"""
import bpy,json,sys,os,numpy as np,mathutils,math
A=sys.argv[sys.argv.index('--')+1:]; R=os.path.abspath(os.path.join(os.path.dirname(__file__),'..')); os.chdir(R); C=json.load(open('out/final/catalogue.json')); os.makedirs('model',exist_ok=True); os.makedirs('model/renders',exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True); S=bpy.context.scene; S.unit_settings.system='METRIC'
def col(name,parent=None):
    c=bpy.data.collections.get(name) or bpy.data.collections.new(name); p=parent or S.collection
    if c.name not in [x.name for x in p.children]: p.children.link(c)
    return c
def mat(name,rgb,rough=.5,fibre=False,bump=0.,scale=60.,var=.12,sss=0.,coat=0.,rgb2=None):
    m=bpy.data.materials.new(name); m.use_nodes=True; nt=m.node_tree; N=nt.nodes; L=nt.links; b=N['Principled BSDF']; b.inputs['Roughness'].default_value=rough; b.inputs['Subsurface Weight'].default_value=sss; b.inputs['Subsurface Scale'].default_value=.004; b.inputs['Coat Weight'].default_value=coat; b.inputs['Coat Roughness'].default_value=.25; m.diffuse_color=(*rgb,1)
    if fibre:
        uv=N.new('ShaderNodeUVMap'); uv.uv_map='fibre'; mp=N.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value=(7,430,1); n1=N.new('ShaderNodeTexNoise'); n1.inputs['Scale'].default_value=1; n1.inputs['Detail'].default_value=3; mp2=N.new('ShaderNodeMapping'); mp2.inputs['Scale'].default_value=(5,120,1); n2=N.new('ShaderNodeTexNoise'); n2.inputs['Scale'].default_value=1; n2.inputs['Detail'].default_value=2
        L.new(uv.outputs[0],mp.inputs[0]); L.new(mp.outputs[0],n1.inputs[0]); L.new(uv.outputs[0],mp2.inputs[0]); L.new(mp2.outputs[0],n2.inputs[0]); ad=N.new('ShaderNodeMath'); ad.operation='MULTIPLY_ADD'; ad.inputs[1].default_value=.55; L.new(n1.outputs[0],ad.inputs[0]); m3=N.new('ShaderNodeMath'); m3.operation='MULTIPLY'; m3.inputs[1].default_value=.45; L.new(n2.outputs[0],m3.inputs[0]); L.new(m3.outputs[0],ad.inputs[2])
        cr=N.new('ShaderNodeValToRGB'); e=cr.color_ramp.elements; e[0].position=.36; e[0].color=(*[x*.62 for x in rgb],1); e[1].position=.68; e[1].color=(*(rgb2 or [min(1,x*1.5+.03) for x in rgb]),1); L.new(ad.outputs[0],cr.inputs[0]); at=N.new('ShaderNodeAttribute'); at.attribute_name='tend'; mx=N.new('ShaderNodeMix'); mx.data_type='RGBA'; L.new(at.outputs['Fac'],mx.inputs['Factor']); L.new(cr.outputs[0],mx.inputs['A']); mx.inputs['B'].default_value=(.74,.68,.56,1); oi=N.new('ShaderNodeObjectInfo'); hs=N.new('ShaderNodeHueSaturation'); mr=N.new('ShaderNodeMapRange'); mr.inputs['To Min'].default_value=.82; mr.inputs['To Max'].default_value=1.18; L.new(oi.outputs['Random'],mr.inputs[0]); L.new(mr.outputs[0],hs.inputs['Value']); L.new(mx.outputs['Result'],hs.inputs['Color']); L.new(hs.outputs[0],b.inputs['Base Color']); h=ad.outputs[0]
    else:
        tc=N.new('ShaderNodeTexCoord'); n=N.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value=scale; n.inputs['Detail'].default_value=5; L.new(tc.outputs['Object'],n.inputs[0]); cr=N.new('ShaderNodeValToRGB'); e=cr.color_ramp.elements; e[0].position=.3; e[0].color=(*[x*(1-var) for x in rgb],1); e[1].position=.7; e[1].color=(*(rgb2 or [min(1,x*(1+var)) for x in rgb]),1); L.new(n.outputs[0],cr.inputs[0]); L.new(cr.outputs[0],b.inputs['Base Color']); h=n.outputs[0]
    if bump: bp=N.new('ShaderNodeBump'); bp.inputs['Strength'].default_value=bump; bp.inputs['Distance'].default_value=.0012; L.new(h,bp.inputs['Height']); L.new(bp.outputs[0],b.inputs['Normal'])
    return m
MT=dict(muscle=mat('muscle',(.300,.034,.026),.42,True,.45,sss=.03,coat=.22,rgb2=(.455,.082,.056)),bone=mat('bone',(.74,.64,.46),.55,bump=.12,scale=45,var=.16),cartilage=mat('cartilage',(.56,.66,.70),.35,bump=.03,coat=.3),tendon=mat('tendon',(.78,.73,.62),.36,bump=.06,scale=90,coat=.3),hoof=mat('hoof',(.055,.045,.038),.42,bump=.15,scale=30),skin=mat('skin',(.205,.085,.036),.62,bump=.35,scale=260,var=.25),switch=mat('switch',(.05,.028,.016),.7,bump=.4,scale=200),eye=mat('eye',(.03,.018,.012),.06,coat=1.),nerve=mat('nerve',(.80,.66,.25),.4),artery=mat('artery',(.55,.035,.03),.35,coat=.3),vein=mat('vein',(.10,.13,.36),.35,coat=.3),brain=mat('brain',(.72,.46,.42),.4,coat=.3))
OC={'heart':(.36,.060,.045),'diaphragm':(.42,.09,.07),'lung':(.70,.32,.30),'trachea':(.72,.70,.62),'bronch':(.72,.70,.62),'larynx':(.72,.70,.62),'oesophagus':(.56,.24,.20),'rumen':(.50,.38,.24),'reticulum':(.45,.31,.18),'omasum':(.40,.26,.16),'abomasum':(.58,.29,.23),'liver':(.20,.042,.030),'spleen':(.20,.055,.10),'kidney':(.25,.045,.032),'caecum':(.36,.36,.22),'colon':(.42,.34,.21),'duodenum':(.62,.32,.25),'jejunum':(.64,.33,.27),'uterus':(.60,.25,.26),'ovaries':(.70,.42,.30),'urinary':(.66,.52,.32),'ureters':(.66,.52,.32),'gallbladder':(.20,.28,.10),'tongue':(.55,.20,.19),'udder':(.66,.36,.31)}
def omat(k):
    for p,c in OC.items():
        if k.startswith(p): n='organ_'+p; return bpy.data.materials.get(n) or mat(n,c,.34,bump=.10 if p!='rumen' else .16,scale=55,var=.14,sss=.05,coat=.35)
    return bpy.data.materials.get('organ_x') or mat('organ_x',(.6,.4,.3))
SYS={'bone':'1 Skeleton','cartilage':'2 Cartilage and discs','tendon':'3 Tendons and ligaments','muscle':'4 Muscles','organ':'5 Organs','vessel':'6 Vessels','nerve':'7 Nerves','integument':'8 Skin and claws'}; OB={}
for c in C:
    d=np.load(f"out/final/{c['id']}.npz"); v,f=d['v'],d['f']; me=bpy.data.meshes.new(c['id']); me.vertices.add(len(v)); me.vertices.foreach_set('co',v.ravel()); me.loops.add(f.size); me.loops.foreach_set('vertex_index',f.ravel()); me.polygons.add(len(f)); me.polygons.foreach_set('loop_start',np.arange(0,f.size,3)); me.polygons.foreach_set('use_smooth',np.ones(len(f),bool)); me.update(calc_edges=True)
    if 'uv' in d.files: u=me.uv_layers.new(name='fibre'); u.data.foreach_set('uv',d['uv'][f.ravel()].ravel()); a=me.attributes.new('tend','FLOAT','POINT'); a.data.foreach_set('value',d['tend'])
    k=c['id']; s=c['system']; m=MT['muscle'] if s=='muscle' else MT['bone'] if s=='bone' else MT['cartilage'] if s=='cartilage' else MT['tendon'] if s=='tendon' else (MT['brain'] if k=='brain' else MT['nerve']) if s=='nerve' else (MT['artery'] if k=='arteries' else MT['vein']) if s=='vessel' else MT['eye'] if k=='eyeball' else (MT['hoof'] if 'hoof' in k or 'dew' in k else MT['switch'] if k=='tail_switch' else MT['skin']) if s=='integument' else omat(k); me.materials.append(m)
    P=col(SYS[s]); P=col(f"{SYS[s][0]} {c['group']}",P)
    for sd in (('L','R') if c['side']=='LR' else ('',)):
        o=bpy.data.objects.new(c['id']+('_'+sd if sd else ''),me); P.objects.link(o); OB[o.name]=(o,c)
        if sd=='R': o.scale=(1,-1,1)
        for q in ('latin','en','de','system','group'): o[q]=c[q]
        o['volume_ml']=c['volume_ml']
print('objects',len(OB))
if 'glb' in A:
    for sel,name in ((None,'cow_anatomy'),):
        bpy.ops.export_scene.gltf(filepath=f'model/{name}.glb',export_format='GLB',export_draco_mesh_compression_enable=True,export_draco_mesh_compression_level=6,export_draco_position_quantization=15,export_draco_normal_quantization=8,export_draco_texcoord_quantization=12,export_normals=True,export_extras=True,export_yup=True,export_materials='EXPORT',export_attributes=False); print('glb',os.path.getsize(f'model/{name}.glb')/1e6)
# ---------------- studio
w=bpy.data.worlds.new('w'); S.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.82,.86,.92,1); w.node_tree.nodes['Background'].inputs[1].default_value=.50
def area(n,loc,size,e,c=(1,1,1),tgt=(0,0,.8)):
    l=bpy.data.lights.new(n,'AREA'); l.energy=e; l.size=size; l.color=c; o=bpy.data.objects.new(n,l); o.location=loc; o.rotation_euler=(mathutils.Vector(tgt)-mathutils.Vector(loc)).to_track_quat('-Z','Y').to_euler(); S.collection.objects.link(o); return o
K1=area('key',(1.6,3.2,3.4),1.6,150,(1,.96,.90)); K2=area('fill',(-2.6,3.0,1.2),2.4,46,(.86,.92,1)); K3=area('rim',(-1.0,-2.6,3.4),1.6,90,(.92,.96,1)); K4=area('front',(3.6,-.4,1.6),1.8,60)
pl=bpy.data.meshes.new('floor'); pl.from_pydata([(-40,-40,0),(40,-40,0),(40,40,0),(-40,40,0)],[],[(0,1,2,3)]); fo=bpy.data.objects.new('floor',pl); fm=mat('floor',(.80,.80,.79),.9,var=.0); pl.materials.append(fm); S.collection.objects.link(fo); fo.is_shadow_catcher=True
cam=bpy.data.cameras.new('cam'); co=bpy.data.objects.new('cam',cam); S.collection.objects.link(co); S.camera=co
S.render.engine='CYCLES'; S.cycles.device='CPU'; S.cycles.samples=56; S.cycles.use_denoising=True; S.cycles.max_bounces=5; S.view_settings.view_transform='AgX'; S.view_settings.look='AgX - Medium High Contrast'; S.view_settings.exposure=-.05; S.render.film_transparent=True
if 'save' in A: bpy.ops.wm.save_as_mainfile(filepath='model/cow_anatomy.blend',compress=True); print('blend',os.path.getsize('model/cow_anatomy.blend')/1e6)
def view(name,d,center,span,size,show,lens=95,mirror=False):
    for n,(o,c) in OB.items(): o.hide_render=not show(n,c)
    d=mathutils.Vector(d).normalized(); cam.lens=lens; cam.sensor_width=36; dist=span*lens/36; c=mathutils.Vector(center); co.location=c+d*dist; co.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler(); s=-1 if mirror else 1
    for l,b in ((K1,(1.6,3.2,3.4)),(K2,(-2.6,3.0,1.2)),(K3,(-1.0,-2.6,3.4))): l.location=(b[0],b[1]*s,b[2]); l.rotation_euler=(mathutils.Vector((0,0,.8))-l.location).to_track_quat('-Z','Y').to_euler()
    S.render.resolution_x,S.render.resolution_y=size; S.render.filepath=f'{R}/model/renders/{name}.png'; bpy.ops.render.render(write_still=True); IM=bpy.data.images.load(S.render.filepath,check_existing=False); px=np.empty(IM.size[0]*IM.size[1]*4,np.float32); IM.pixels.foreach_get(px); px=px.reshape(IM.size[1],IM.size[0],4); yy=np.linspace(0,1,IM.size[1])[:,None,None]; bg=np.array([.905,.900,.885])*(1-.0*yy)+.055*yy; px[...,:3]=px[...,:3]*px[...,3:]+bg*(1-px[...,3:]); px[...,3]=1; IM.pixels.foreach_set(px.ravel()); IM.filepath_raw=S.render.filepath; IM.file_format='PNG'; IM.save(); bpy.data.images.remove(IM); print('rendered',name)
thin={'cutaneus_trunci','cutaneus_omobr'}; B={'bone','cartilage'}
isR=lambda n:n.endswith('_R')
V=dict(
 skin=lambda:view('1_skin',(.30,1,.12),(0,0,.72),2.75,(1800,1180),lambda n,c:c['system']=='integument' or c['id'] in('eyeball','skull','udder')),
 muscles=lambda:view('2_muscles',(.10,1,.08),(0,0,.72),2.72,(1800,1180),lambda n,c:c['system'] in('muscle','bone','cartilage','tendon') and c['id'] not in thin or c['id'] in('eyeball','udder') or 'hoof' in c['id'] or 'dewclaw' in c['id']),
 muscles_q=lambda:view('3_muscles_front',(1,.80,.28),(.05,0,.74),2.35,(1500,1300),lambda n,c:c['system'] in('muscle','bone','cartilage','tendon') and c['id'] not in thin or c['id'] in('eyeball','udder') or 'hoof' in c['id'] or 'dewclaw' in c['id']),
 organs_l=lambda:view('4_organs_left',(.05,1,.06),(0,0,.74),2.72,(1800,1180),lambda n,c:(c['system'] in('organ','vessel','nerve') and not c['id']=='diaphragm') or (c['system'] in B|{'tendon'} and (isR(n) or c['side']=='M') and not c['id'].startswith(('lamina','sacro')))),
 organs_r=lambda:view('5_organs_right',(.05,-1,.06),(0,0,.74),2.72,(1800,1180),lambda n,c:(c['system'] in('organ','vessel','nerve') and not c['id']=='diaphragm') or (c['system'] in B|{'tendon'} and (not isR(n) or c['side']=='M') and not c['id'].startswith(('lamina','sacro'))),mirror=True),
 skeleton=lambda:view('6_skeleton',(.45,1,.14),(0,0,.74),2.62,(1800,1180),lambda n,c:c['system'] in B or c['id']=='funiculus_nuchae'),
 half=lambda:view('7_cut_half',(.12,-1,.06),(0,0,.74),2.72,(1800,1180),lambda n,c:(not isR(n)) and (c['system'] in('muscle','tendon') or c['system'] in B or c['id'] in('spinal_cord','udder','diaphragm','brain')) and c['id'] not in thin,mirror=True))
if 'render' in A:
    for k in A[A.index('render')+1].split(','): V[k]()
