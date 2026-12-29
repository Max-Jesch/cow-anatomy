"""Blender Workbench renderer. blender -b -P render.py -- job.json
job: {out, size:[w,h], views:[{name,dir:[x,y,z],up?,center?,span?}], items:[{file(npz v,f),color:[r,g,b],alpha?}], cavity?}"""
import bpy,json,sys,numpy as np,mathutils
job=json.load(open(sys.argv[sys.argv.index('--')+1]))
bpy.ops.wm.read_factory_settings(use_empty=True); S=bpy.context.scene
allv=[]
for it in job['items']:
    d=np.load(it['file']); v=d['v'].astype(np.float32); f=d['f'].astype(np.int32)
    if it.get('mirror'): v=v*np.array([1,-1,1],np.float32); f=f[:,::-1]
    me=bpy.data.meshes.new('m'); me.vertices.add(len(v)); me.vertices.foreach_set('co',v.ravel())
    me.loops.add(f.size); me.loops.foreach_set('vertex_index',f.ravel()); me.polygons.add(len(f))
    me.polygons.foreach_set('loop_start',np.arange(0,f.size,3)); me.update(calc_edges=True); me.validate()
    if it.get('smooth',True): me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool))
    o=bpy.data.objects.new('o',me); c=it.get('color',[.9,.85,.75]); o.color=(*c,it.get('alpha',1)); S.collection.objects.link(o); allv.append(v)
A=np.vstack(allv); lo,hi=A.min(0),A.max(0)
S.render.engine='BLENDER_WORKBENCH'; sh=S.display.shading; sh.light='STUDIO'; sh.color_type='OBJECT'; sh.show_cavity=job.get('cavity',True); sh.cavity_type='BOTH'; sh.show_shadows=False
sh.show_specular_highlight=job.get('spec',False)
S.display.render_aa='8'; S.render.film_transparent=False
w=bpy.data.worlds.new('w'); w.color=(1,1,1); S.world=w; sh.background_type='WORLD'
S.view_settings.view_transform='Standard'
S.render.resolution_x,S.render.resolution_y=job.get('size',[1600,1000])
cam=bpy.data.cameras.new('c'); cam.type='ORTHO'; co=bpy.data.objects.new('c',cam); S.collection.objects.link(co); S.camera=co
for vw in job['views']:
    d=mathutils.Vector(vw['dir']).normalized(); q=(-d).to_track_quat('-Z','Y') if abs(d.z)<.99 else None
    if q is None: # top/bottom views: head to the right
        X=mathutils.Vector((1,0,0)); Z=d; Y=Z.cross(X); q=mathutils.Matrix((X,Y,Z)).transposed().to_quaternion()
    c=mathutils.Vector(vw.get('center',((lo+hi)/2).tolist())); R=float(np.linalg.norm(hi-lo))
    co.rotation_mode='QUATERNION'; co.rotation_quaternion=q; co.location=c+d*R*2; cam.clip_end=R*5; cam.clip_start=R*.001 if not vw.get('clip') else R*2-vw['clip']
    M=np.array(q.to_matrix()); p=(A-np.array(c))@M; a=S.render.resolution_x/S.render.resolution_y
    sp=vw.get('span') or max(2*abs(p[:,0]).max(),2*abs(p[:,1]).max()*a)*1.04
    cam.ortho_scale=sp if a>=1 else sp/a
    S.render.filepath=f"{job['out']}_{vw['name']}.png"; bpy.ops.render.render(write_still=True)
