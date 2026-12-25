import bpy
from mathutils import Vector
from math import radians,sin,cos
from pathlib import Path
out=Path(__file__).resolve().parent/'angles'
out.mkdir(exist_ok=True)
sc=bpy.context.scene
sc.render.use_persistent_data=True
sc.cycles.samples=4
sc.cycles.adaptive_min_samples=3
sc.render.resolution_x=740
sc.render.resolution_y=646
for i,(az,el) in enumerate([(39,12),(41,13.5),(36,12.8)]):
    bpy.data.objects['Head  ·  pivot'].rotation_euler.x=radians(-13.3)
    a,b=map(radians,[az,el])
    dir=Vector((sin(a)*cos(b),-cos(a)*cos(b),sin(b)))
    sc.camera.location=Vector((.004,-.023,.172))+dir*1.144
    sc.camera.rotation_euler=(-dir).to_track_quat('-Z','Y').to_euler()
    sc.render.filepath=str(out/f'B{i}.png')
    bpy.ops.render.render(write_still=True)
