"""Blender CPU previews; source geometry and delivered OBJ coordinates are unchanged."""
import bpy,sys,json,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix

out=Path(sys.argv[sys.argv.index('--')+1]);model=out/'model';cameras=json.loads((model/'cameras.json').read_text())
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
bpy.ops.wm.obj_import(filepath=str(model/'model.obj'),forward_axis='NEGATIVE_Z',up_axis='Y')
objects=list(bpy.context.selected_objects);vertices=np.concatenate([np.array([v.co[:] for v in obj.data.vertices]) for obj in objects])
origin=np.median(vertices,axis=0);_,_,axes=np.linalg.svd(vertices[::max(1,len(vertices)//20000)]-origin,full_matrices=False)
up=axes[0];rt=np.array(cameras[0]['cam_from_world']);camera=-rt[:,:3].T@rt[:,3]
if up@(-rt[1,:3])<0:up=-up
front=camera-origin;front-=up*(front@up);front/=np.linalg.norm(front);right=np.cross(front,up);right/=np.linalg.norm(right)
basis=np.column_stack([right,front,up]);p=(vertices-origin)@basis;lo,hi=np.quantile(p,[.005,.995],axis=0)
scale=2/max(hi[2]-lo[2],1e-10);center=(lo+hi)/2;linear=scale*basis.T
matrix=np.eye(4);matrix[:3,:3]=linear;matrix[:3,3]=-linear@origin-scale*center
for obj in objects:
    obj.matrix_world=Matrix(matrix.tolist());obj.data.polygons.foreach_set('use_smooth',np.ones(len(obj.data.polygons),bool))
    for mat in obj.data.materials:
        mat.use_nodes=True;nodes=mat.node_tree.nodes;texture=next((n for n in nodes if n.type=='TEX_IMAGE'),None)
        emission=nodes.new('ShaderNodeEmission')
        if texture:mat.node_tree.links.new(texture.outputs['Color'],emission.inputs['Color'])
        else:emission.inputs['Color'].default_value=(.35,.35,.35,1)
        output=next(n for n in nodes if n.type=='OUTPUT_MATERIAL');mat.node_tree.links.new(emission.outputs[0],output.inputs['Surface'])
scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=12
scene.cycles.use_denoising=True;scene.render.threads_mode='FIXED';scene.render.threads=2
scene.render.resolution_x=640;scene.render.resolution_y=900;scene.render.resolution_percentage=100
scene.view_settings.view_transform='Standard';scene.view_settings.look='None';scene.world.color=(.15,.15,.15)
data=bpy.data.cameras.new('Review');cam=bpy.data.objects.new('Review',data);bpy.context.collection.objects.link(cam);scene.camera=cam;data.type='ORTHO'
def aim(obj,target):
    forward=(Vector(target)-obj.location).normalized();right=forward.cross(Vector((0,0,1))).normalized();up=right.cross(forward)
    obj.rotation_euler=Matrix((right,up,-forward)).transposed().to_euler()
shots=[('front',(0,5,.1),(0,0,0),2.3),('back',(0,-5,.1),(0,0,0),2.3),('oblique',(3,5,.1),(0,0,0),2.3)]
for name,pos,target,size in shots:
    cam.location=pos;aim(cam,target);data.ortho_scale=size;scene.render.filepath=str(model/('preview_'+name+'.png'));bpy.ops.render.render(write_still=True)
gray=bpy.data.materials.new('Geometry only');gray.diffuse_color=(.5,.55,.6,1);scene.view_layers[0].material_override=gray
scene.view_settings.view_transform='AgX'
for position in [(3,4,5),(-3,-4,3)]:
    light=bpy.data.lights.new('Review light','AREA');light.energy=180;light.size=3
    obj=bpy.data.objects.new('Review light',light);bpy.context.collection.objects.link(obj);obj.location=position;aim(obj,(0,0,0))
cam.location=shots[0][1];aim(cam,shots[0][2]);scene.render.filepath=str(model/'geometry_front.png');bpy.ops.render.render(write_still=True)
