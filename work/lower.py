from cat import *
from dwarf import reshape,reshape_normals
import sys
variant=sys.argv[1]
dst=BASE/variant
dst.mkdir(exist_ok=True)
folder=BASE/('web' if variant=='compact' else 'coat')
for path in sorted(folder.glob('0[789]*.npz')):
    d=dict(np.load(path))
    v=reshape(d['v'])
    d.update(v=v,n=normals(v,d['f']))
    if 'h' in d:
        # Match the cooler grey guard hairs and the light tips visible on the paws.
        def tint(points):
            x,y,z=points.T
            flank=smooth(6.8,17.2,z)*smooth(-19,-12,y)
            paws=smooth(7.8,2.0,z)*smooth(6.,12.,abs(y))
            return 1.0+flank[:,None]*col([.014,.064,.092])+paws[:,None]*col([.079,.133,.199])
        d['c']=np.clip(d['c']*tint(d['v']),2,255)
        d['k']=np.clip(d['k']*tint(d['h'][:,0])[:,None,:],2,255)
        d['gn']=reshape_normals(d['h'][:,0],d['gn'])
        d['h']=reshape(d['h'])
    print(path.stem,v.min(0),v.max(0))
    np.savez(dst/path.name,**d)
