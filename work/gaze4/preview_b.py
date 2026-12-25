from pathlib import Path
import sys
import numpy as np
base=Path(__file__).resolve().parent
pidan=base.parent/'pidan'
sys.path.insert(0,str(pidan))
from cat import eye_mesh, eye_polar, optics
from iris_b import iris

for side,name in [(-1,"03Eye.R"),(1,"03Eye.L")]:
    v,f,c=eye_mesh(side)
    p=v[:-288]
    t,u,q=eye_polar(abs(p[:,0]),p[:,2])
    colors=iris(p,side,t,u,q)
    print(name,colors.shape,colors.dtype,np.percentile(colors,[1,25,50,75,99],axis=0))
    assert np.isfinite(colors).all()
    assert colors.dtype==np.float32 and colors.shape==p.shape
    v=optics.shape(v)*optics.scale
    np.savez(base/(name+'.npz'),v=v,f=f.astype('i'),c=np.vstack((colors,colors[-288:])),kind='eye',head=True)

code=(pidan/'studio.py').read_text()
code=code.replace('else root/tag', 'else root/(tag+"_b")')
code=code.replace('for p in sorted(root.glob',"""for name in ['01Face','04Lid.L','04Lid.R','05Nose']:
    add_part(BASE.parent/'pidan'/'compact'/(name+'.npz'))
for p in sorted(root.glob""")
code=code.replace("    sc.camera,aspect=views[tag]","""    sc.camera,aspect=views[tag]
    sc.render.use_border=True
    sc.render.use_crop_to_border=True
    sc.render.border_min_x=.29
    sc.render.border_max_x=.725
    sc.render.border_min_y=.38
    sc.render.border_max_y=.54""")
(base/'preview_blender.py').write_text(code)
