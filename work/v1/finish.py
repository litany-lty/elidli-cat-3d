import numpy as np
import make
from cat import *
from groom import lines,whisker_tubes
for folder in ['coat','web']:
    make.out=BASE/folder
    make.make_pads()
    for side,tag in ((1,'L'),(-1,'R')):
        make.save('03Eye.'+tag,'eye',*eye_mesh(side),True)
    for typ in ('lip','whisker'):
        path=make.out/('06'+typ+'.npz')
        d=dict(np.load(path))
        verts=d['v']
        width=10 if typ=='lip' else 5
        v=verts.reshape(-1,29,width,3)
        direction=v[:,-2]-v[:,-2].mean(1,keepdims=True)
        v[:,-1]+=unit(direction)*.00025
        if folder=='web' and typ=='whisker':
            ctr=v.mean(2,keepdims=True)
            v[:]=ctr+1.338*(v-ctr)
        make.save(path.stem,typ,verts,d['f'],d['c'],True)
