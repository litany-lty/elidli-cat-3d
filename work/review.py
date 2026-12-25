from cat import *
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

points=[]
count=0
for path in sorted((BASE/'coat').glob('*.npz')):
    obj=np.load(path)
    v,f,kind=obj['v'],obj['f'],str(obj['kind'])
    h=obj['h'] if 'h' in obj else None
    incidence=coo_matrix((np.ones(3*len(f),'i'),(f.ravel(),np.roll(f,-1,axis=1).ravel())),shape=(len(v),len(v))).tocsr()
    uneven=(incidence-incidence.T).nnz
    groups,labels=connected_components(incidence,directed=False)
    print(path.stem, 'verts',len(v),'islands',groups,'open',uneven,'bad normals',sum(length(obj['n'])<.99),'colors',np.round(obj['c'].mean(0),1))
    if h is not None:
        count+=len(h)
        v=np.concatenate((v,h[:,-1]))
    if obj['head']:
        v=v@HEAD.T+ORIGIN
    points.append(v)
v=np.vstack(points)
print('hairs',count,'extents',v.min(0),v.max(0))
for az,el,target,dist,width,ar in [(39,19,(1.6,-1.8,17.9),116.2,62.2,1.145),(35,18,(1.3,-1.9,17.84),116.2,60.2,1.13),(40,16,(1.198,-1.711,18.31),109.2,60.6,1.155)]:
    a,b=np.deg2rad([az,el])
    eye=col([sin(a)*cos(b),-cos(a)*cos(b),sin(b)])
    right=col([cos(a),sin(a),0])
    up=np.cross(eye,right)
    delta=v-np.asarray(target,'f')
    depth=dist-delta@eye
    px=(delta@right)*dist/width/depth
    py=(delta@up)*dist/width*ar/depth
    print(az,el,'margins LRTB',np.round([.5+px.min(),.5-px.max(),.5-py.max(),.5+py.min()],3))
