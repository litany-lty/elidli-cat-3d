"""Write a portable glTF 2.0 model with baked vertex colour, iris detail, and short fur."""
import json
import sys
import struct
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
from cat import *

directory=BASE/'compact'
output=Path(sys.argv[1])
rn=np.random.default_rng(1912)
doc=dict(asset=dict(version='2.0',generator='Portrait • Feline study'),
         extensionsUsed=['KHR_materials_specular'],buffers=[],bufferViews=[],accessors=[],materials=[],
         nodes=[],meshes=[],scene=0,scenes=[dict(name='Cat',nodes=[])])
buffer=bytearray()
material_ids={}
def material(key):
    if key in material_ids:
        return material_ids[key]
    roughness,spec={'eye':(.139,.702),'lid':(.327,.513),'nose':(.448,.367),
                    'whisker':(.42,.402),'lip':(.56,.237),'pads':(.54,.36),
                    'coat':(.823,.073),'hair':(.861,.048)}[key]
    data=dict(name=key.title(),pbrMetallicRoughness=dict(metallicFactor=0,roughnessFactor=roughness),
              extensions={'KHR_materials_specular':dict(specularFactor=spec)})
    if key=='hair':
        data['doubleSided']=True
    index=len(doc['materials'])
    doc['materials'].append(data)
    material_ids[key]=index
    return index

def attr(data,typ,component,indices=False,normalized=False):
    data=np.ascontiguousarray(data)
    assert np.all(np.isfinite(data))
    block=dict(buffer=0,byteOffset=len(buffer),byteLength=data.nbytes,target=34963 if indices else 34962)
    buffer.extend(data.tobytes())
    buffer.extend(bytes((-len(buffer))%4))
    ref=dict(bufferView=len(doc['bufferViews']),componentType=component,count=len(data),type=typ)
    if normalized:
        ref['normalized']=True
    if component==5126:
        ref.update(min=data.min(0).tolist(),max=data.max(0).tolist())
    doc['bufferViews'].append(block)
    index=len(doc['accessors'])
    doc['accessors'].append(ref)
    return index

def rot(v):
    return xyz(v[:,0],v[:,2],-v[:,1])

def mesh(name,kind,v,f,n,c):
    c=np.clip(c/255,0,1)
    linear=np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
    if kind=='eye':
        rgba=np.c_[linear,np.ones(len(c))].astype('f')
        color=attr(rgba,'VEC4',5126)
    else:
        rgba=np.c_[np.rint(255*linear),np.full(len(c),255)].astype('uint8')
        color=attr(rgba,'VEC4',5121,normalized=True)
    normal=unit(n)
    a=length(normal)<.999
    normal[a]=col([0,0,1])
    prim=dict(attributes=dict(POSITION=attr(rot(v)*.01,'VEC3',5126),
                              NORMAL=attr(rot(normal),'VEC3',5126),
                              COLOR_0=color),material=material(kind))
    if f is not None:
        assert f.min()>=0 and f.max()<len(v)
        small=len(v)<65535
        idx=f.astype('<u2' if small else '<u4').ravel()
        prim['indices']=attr(idx,'SCALAR',5123 if small else 5125,True)
    doc['scenes'][0]['nodes'].append(len(doc['nodes']))
    doc['nodes'].append(dict(name=name,mesh=len(doc['meshes'])))
    doc['meshes'].append(dict(name=name,primitives=[prim]))

def coarse(kind,name,v,n,f,c):
    dims={'eye':(113,288,2,2),'ear':(98,156,2,2),'nose':(100,192,2,2),'tail':(234,96,2,2)}
    if kind not in dims:
        return v,n,f,c
    rows,cols,ds,dt=dims[kind]
    idx=np.arange(rows*cols).reshape(rows,cols)
    ids=idx[np.unique(np.r_[np.arange(0,rows,ds),rows-1]),::dt]
    reverse=kind=='eye' and name.endswith('.L') or kind=='ear' and name.endswith('.R') or kind=='nose'
    f=closed_rows(*ids.shape,reverse)
    ids=ids.ravel()
    return v[ids],n[ids],f,c[ids]

def ambient(parts):
    # Integrate cosine-weighted hemispheric visibility onto the shorter realtime coat.
    v=np.concatenate([a['v'] for a in parts])
    n=np.concatenate([a['n'] for a in parts])
    masks=np.concatenate([np.full(len(a['v']),a['kind'] in ['head','ear','body','tail','nose']) for a in parts])
    step=.174
    dim=2*int(np.ceil(length(v).max()/step)+4)
    total=np.zeros(len(v),'f')
    loss=np.zeros(len(v),'f')
    for i in range(64):
        z=(i+.5)/32-1
        th=i*2.39996323
        view=col([cos(th)*sqrt(1-z*z),sin(th)*sqrt(1-z*z),z])
        right=unit(np.cross(view,col([0,0,1])))
        up=np.cross(right,view)
        x=np.int32((v@right)/step+dim/2)
        y=np.int32((v@up)/step+dim/2)
        depth=v@view
        table=np.full((dim,dim),-1.e6,'f')
        np.maximum.at(table,(y[masks],x[masks]),depth[masks])
        d=np.maximum(maximum_filter(table,size=3)[y,x]-depth,0)
        weight=np.clip(n@view,0,1)
        total+=weight
        loss+=weight*smooth(.44,1.146,d)*(.39+.61*np.exp(-.072*d))
    ao=np.maximum(.421,1-.726*loss/np.maximum(total,1e-5))
    return np.split(ao,np.cumsum([len(a['v']) for a in parts])[:-1])

def hair(part,ao):
    p=part['h']
    n=part['gn']
    r=part['r'][:,0]
    c=part['k']
    kind=part['kind']
    length_factor=dict(head=.871,body=.802,tail=.825,ear=.811)[kind]
    width=dict(head=3.47,body=3.871,tail=3.792,ear=3.26)[kind]
    root=p[:,0]+.166*(p[:,1]-p[:,0])
    tip=root+(p[:,-1]-root)*length_factor
    direction=unit(tip-root)
    side=unit(np.cross(direction,n))
    ramp=rn.normal(0,.33,len(p)).astype('f')
    face=unit(np.cross(side,direction))
    B=unit(side+face*ramp[:,None])*(r*width)[:,None]
    verts=np.stack((root-B,root+B,tip),axis=1).reshape(-1,3)
    normals=unit(n+.119*side*ramp[:,None]+.022*direction)
    norm=np.repeat(normals,3,axis=0)
    near=cKDTree(part['v']).query(root,workers=4)[1]
    shadow=ao[near,None]
    basecol=(c[:,1]*.583+c[:,0]*.417)*shadow
    topcol=(c[:,3]*.833+c[:,1]*.167)*shadow
    colors=np.stack((basecol,basecol,topcol),axis=1).reshape(-1,3)
    mesh('Fur · '+part['name'],'hair',verts,None,norm,colors)

parts=[]
for path in sorted(directory.glob('*.npz')):
    item={k:v for k,v in np.load(path).items()}
    name=path.stem[2:]
    kind=str(item['kind'])
    item.update(kind=kind,name=name)
    v,n,f,c=coarse(kind,name,item['v'],item['n'],item['f'],item['c'])
    item.update(v=v,n=n,f=f,c=c)
    if item['head']:
        for k in ('v','h'):
            if k in item: item[k]=item[k]@HEAD.T+ORIGIN
        for k in ('n','gn'):
            if k in item: item[k]=item[k]@HEAD.T
    parts.append(item)

for part,ao in zip(parts,ambient(parts)):
    name=part['name']
    kind=part['kind']
    v,n,c=part['v'],part['n'],part['c']
    if 'h' in part:
        variant=rn.standard_normal(len(v)).astype('f')*.107
        c=c*(1+variant[:,None])
        c*=ao[:,None]
        mat='coat'
    else:
        mat=kind
        c*=.73+.27*ao[:,None]
    mesh(name,mat,v,part['f'],n,c)
    if 'h' in part: hair(part,ao)

# Reuse the identical body buffers from the previous revision. A change in
# strand count on the face otherwise changes the RNG stream used for the body.
old=(BASE.parent/'v2'/'Cat.glb').read_bytes()
n=struct.unpack_from('<I',old,12)[0]
prior=json.loads(old[20:20+n])
assert doc['meshes'][-5:]==prior['meshes'][-5:]
assert doc['meshes'][-5]['name']=='Body'
first=min(doc['meshes'][-5]['primitives'][0]['attributes'].values())
start=doc['bufferViews'][first]['byteOffset']
prev=prior['bufferViews'][first]['byteOffset']
assert len(buffer)-start==len(old)-28-n-prev
buffer[start:]=old[28+n+prev:]
doc['accessors'][first:]=prior['accessors'][first:]
doc['buffers'].append(dict(byteLength=len(buffer)))
metadata=json.dumps(doc,ensure_ascii=False,separators=(',',':')).encode()
metadata+=b' '*((-len(metadata))%4)
with output.open('wb') as dest:
    dest.write(struct.pack('<4sIII4s',b'glTF',2,len(metadata)+len(buffer)+28,len(metadata),b'JSON'))
    dest.write(metadata)
    dest.write(struct.pack('<I4s',len(buffer),b'BIN\0'))
    dest.write(buffer)
print(len(doc['meshes']),'meshes,',output.stat().st_size,'bytes')
