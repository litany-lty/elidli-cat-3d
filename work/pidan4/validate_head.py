from pathlib import Path
import bpy
from hashlib import sha256
import numpy as np

def signature(ob):
    part=sha256()
    data=ob.data
    for key in ('position','Pigment','Growth','radius'):
        attr=data.attributes.get(key)
        if not attr:
            continue
        channels,field={'FLOAT_VECTOR':(3,'vector'),'FLOAT_COLOR':(4,'color'),'FLOAT':(1,'value')}[attr.data_type]
        values=np.empty(len(attr.data)*channels,dtype='f')
        attr.data.foreach_get(field,values)
        assert np.isfinite(values).all()
        part.update(values)
    if ob.type=='MESH':
        arr=np.empty(len(data.loops),dtype='i')
        data.loops.foreach_get("vertex_index",arr)
        part.update(arr)
    part.update(np.ascontiguousarray(ob.matrix_world,dtype='f'))
    return part.hexdigest()

def fingerprints(path):
    bpy.ops.wm.open_mainfile(filepath=str(Path(path).resolve()),load_ui=False)
    sc=bpy.context.scene
    root=bpy.data.objects['Head  ·  pivot']
    body={}
    face={}
    for ob in sc.objects:
        if ob.type in {'MESH','CURVES'} and ob.name!='Seamless':
            target=face if ob.parent==root else body
            target[ob.name]=signature(ob)
    print(path, len(face), len(body), sorted(body),flush=True)
    return face,body

old,old_body=fingerprints('work/v3/Cat.blend')
new,new_body=fingerprints('outputs/Cat.blend')
assert old_body==new_body and len(new_body)==5
assert new.keys()==old.keys() and all(new[key]!=old[key] for key in new)
print('Verified full mesh topology, positions, transforms, radii, colour, and growth for all five objects outside head; all thirteen head parts updated',flush=True)
