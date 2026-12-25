import bpy,sys
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
from pathlib import Path

sc=bpy.context.scene
parts=[o for o in sc.objects if o.type=='MESH' and o.name!='Seamless']
coat=[o for o in sc.objects if o.type=='CURVES']
assert len(parts)==13 and len(coat)==5
assert all(o.visible_get() and not o.hide_render for o in parts+coat)
assert not bpy.utils.blend_paths(absolute=True,packed=False,local=True)
assert sc.camera.name.startswith('01')
assert all(o.data.attributes.get('Pigment') for o in parts+coat)
assert all(o.data.attributes.get('Growth') for o in coat)
points=[]
for ob in parts+coat:
    attr=ob.data.attributes['position']
    raw=np.empty(len(attr.data)*3,'f')
    attr.data.foreach_get('vector',raw)
    mat=np.array(ob.matrix_world,'f')
    vec=raw.reshape(-1,3)@mat[:3,:3].T+mat[:3,3]
    points.append(vec)
    assert np.isfinite(vec).all()
points=np.vstack(points)
deps=bpy.context.evaluated_depsgraph_get()
cam=sc.camera
proj=cam.calc_matrix_camera(deps,x=sc.render.resolution_x,y=sc.render.resolution_y)
pv=np.asarray(proj@cam.matrix_world.inverted(),'f')
clip=points@pv[:,:3].T+pv[:,3]
frame=.5+.5*clip[:,:2]/clip[:,3:]
print('Margins',frame.min(0),1-frame.max(0))
assert frame.min()>.023 and frame.max()<.977
print('Meshes',len(parts),'Grooms',len(coat),'Total hairs',sum(len(o.data.curves) for o in coat))
print('Camera',sc.camera.name,'World min/max',points.min(0),points.max(0),'Blender file OK')
