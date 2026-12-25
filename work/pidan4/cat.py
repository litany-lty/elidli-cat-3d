"""Geometry and coat patterns in centimetres. X left paw, -Y forward, Z up."""
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes
import optics

BASE = Path(__file__).resolve().parent
F32 = np.float32
PI = np.pi
sin, cos, sqrt, exp = np.sin, np.cos, np.sqrt, np.exp
ORIGIN = np.array([1.19,-20.18,19.60], 'f')
HEAD_ANGLES=(-11.82,3.26,52.1)
HEAD = Rotation.from_euler('xyz', HEAD_ANGLES,degrees=True).as_matrix().astype('f')

def unit(v):
    return v / np.maximum(1e-8, np.linalg.norm(v,axis=-1,keepdims=True))

def length(v):
    return np.linalg.norm(v,axis=-1)

def xyz(*a):
    return np.stack(np.broadcast_arrays(*a),axis=-1).astype('f')

def dot(a,b):
    return np.sum(a*b,axis=-1)

def col(c):
    return np.asarray(c,dtype='f')

def mix(a,b,t):
    t = np.asarray(t,dtype='f')[...,None]
    return col(a)*(1-t) + col(b)*t

def sat(a):
    return np.clip(a,0,1)

def smooth(lo,hi,a):
    f = sat((a-lo)/(hi-lo))
    return f*f*(3-2*f)

def g(a,s):
    return exp(-np.square(a/s))

def blob(a,b,s,t):
    return exp(-np.square(a/s)-np.square(b/t))

def wave(x,y,z):
    return (sin(x*1.130 + y*2.23 - z*1.75)*.44 + sin(x*2.75 - y*1.3 + z*2.17)*.25
           + cos(x*4.34 + y*2.734 + z*3.43)*.2 + sin(z*6.84-x*3.46+y*5.62)*.11)

def smin(a,b,k):
    d=np.maximum(k-np.abs(a-b),0)
    return np.minimum(a,b)-d*d*(.25/k)

def ell(x,y,z,center,radii,angle=0):
    a,b,c = radii
    dy,dz = y-center[1],z-center[2]
    if angle:
        th=np.deg2rad(angle).astype('f')
        dy,dz=dy*cos(th)+dz*sin(th),dz*cos(th)-dy*sin(th)
    return (sqrt(((x-center[0])/a)**2+(dy/b)**2+(dz/c)**2)-1)*min(a,b,c)

def surface(fn,bounds,step,smooth_steps=2):
    axes=[np.arange(a,b+step*.1,step,dtype='f') for a,b in bounds]
    field=np.empty([len(t) for t in axes],dtype='f')
    for i in range(0,field.shape[0],12):
        field[i:i+12]=fn(axes[0][i:i+12,None,None],axes[1][None,:,None],axes[2][None,None,:])
    verts,faces,_,_=marching_cubes(field,level=0,allow_degenerate=False)
    verts=verts*step+col([a for a,b in bounds])
    for i in range(smooth_steps):
        avg=np.zeros_like(verts)
        weights=np.bincount(faces.ravel())
        for j in range(3):
            np.add.at(avg,faces[:,j],verts[faces[:,(j+1)%3]])
        verts=verts*.38+avg/weights[:,None].astype('f')*.62
    return verts,faces

def normals(v,f):
    result=np.zeros_like(v)
    a,b,c=v[f].transpose(1,0,2)
    vec=np.cross(b-a,c-a)
    for i in range(3):
        np.add.at(result, f[:,i], vec)
    return unit(result)

def grid_faces(n,m,cycle=False,rev=False):
    ix=np.arange(n*m,dtype='i').reshape(n,m)
    if cycle:
        ix=np.c_[ix,ix[:,0]]
    a,b,c,d=[t.ravel() for t in (ix[:-1,:-1],ix[:-1,1:],ix[1:,1:],ix[1:,:-1])]
    f=np.stack((np.c_[a,b,c],np.c_[a,c,d]),axis=1).reshape(-1,3)
    return f[:,::-1] if rev else f

def closed_rows(n,m,reverse=False,top=True):
    faces=grid_faces(n,m,True)
    I=np.arange(m-2)
    cap=np.stack((I*0,I+2,I+1),axis=1)
    faces=np.vstack((faces,cap))
    if top:
        faces=np.vstack((faces,cap[:,::-1]+(n-1)*m))
    return faces[:,::-1] if reverse else faces

# Contours are measured relative to the line through the eye centres.
EX=2.752
EW=1.031
def lid_axis(t):
    u=np.clip(t,-1,1)
    return -.16+u*(.143+u*(.066+u*(.102+u*(.021+.144*u))))

def lid_radius(t,above):
    w=np.clip(t,-1,1)
    lower=.866+.083*w+.028*w*w-.039*w**3
    upper=.829+.018*w+.045*w*w-.065*w**3
    return np.where(above,upper,lower)

def eye_polar(x,z):
    t=(x-EX)/EW
    h=z-lid_axis(t)
    u=h/lid_radius(t,h>0)
    return t,u,sqrt(t*t+u*u)

def lid_xy(t,u):
    z=lid_axis(t)+u*lid_radius(t,u>0)
    return EX+EW*t,z

def orbital_y(x,z,q):
    a=x-EX
    r=np.minimum(2.56,a*a+.926*z*z)
    return -5.821+.186*a-.029*z+.332*r+.036*r*r

def frontal_eye(x,z,q):
    scale=np.minimum(1,1.038/np.maximum(.001,q))
    t,u,_=eye_polar(x,z)
    a,b=lid_xy(t*scale,u*scale)
    return orbital_y(a,b,q)-.057*g(q-1.087,.162)

def skull_field(sx,y,z):
    x=np.abs(sx)
    d=ell(x,y,z,(0,.43,.45),(6.747,5.941,5.702))
    def add(c,r,k,angle=0):
        nonlocal d
        d=smin(d,ell(x,y,z,c,r,angle),k)
    add((2.50,-1.37,2.368),(3.724,3.749,3.437),1.34)
    add((3.106,-1.398,-.67),(3.646,3.861,3.608),1.495)
    add((3.766,-2.161,-1.68),(2.766,3.194,2.463),1.493)
    add((2.478,-3.424,.146),(2.721,1.689,3.147),.867)
    add((2.762,-3.496,1.363),(2.797,2.23,1.802),.928)
    add((0,-1.68,-2.2),(5.357,3.698,2.857),1.048)
    add((0,-3.768,-3.215),(3.943,2.103,1.989),1.137)
    add((0,-4.979,-4.624),(1.677,1.729,1.179),.727)
    add((0,-5.335,-1.428),(1.161,1.01,2.726),.729,-18)
    add((0,-5.863,-2.613),(1.19,1.076,1.023),.521)
    add((1.435,-5.636,-3.463),(1.778,1.673,1.248),.576,1.84)
    d=smin(d,ell(x,y,z,(0,-5.908,-3.273),(.577,1.103,.598)),.216)
    t,u,q=eye_polar(x,z)
    mask=smooth(1.642,1.087,q)*smooth(-2.842,-3.814,y)
    to_front=frontal_eye(x,z,q)+.48*smooth(1.015,.864,q)-y
    d=d*(1-mask)+mask*to_front
    # Shallow tear trough below the inner canthus, and a soft cheek ridge.
    d+=smooth(-3.55,-4.94,y)*(.105*blob(x-1.411-.207*(z+.824),z+1.373,.246,.841)
                             -.097*blob(x-3.25,z+1.617,1.429,.66)
                             +.081*blob(x-2.498,z+3.383,.868,.929)
                             -.082*blob(x-2.79,z-1.311,1.24,.597))
    # Continuity of the split upper lip and the midline below the nose.
    fold=z+3.967+.255*x-.066*x*x
    d+=smooth(-5.64,-6.57,y)*(.079*g(fold,.098)*g(x,1.024)
                              +.03*blob(x,z+3.599,.104,.431)
                              -.091*blob(x-.706,z+3.621,.622,.454))
    return d

def muzzle_y(x,z):
    lo=np.full_like(x,-9.)
    hi=np.full_like(x,-4.)
    for _ in range(15):
        mid=(lo+hi)/2
        test=skull_field(x,mid,z)>0
        lo=np.where(test,mid,lo)
        hi=np.where(test,hi,mid)
    return (lo+hi)/2

# Coat pigment is registered to the head in three views. The eye, nose
# and inner ear each use their own geometry and colour response.
def face_color(p):
    sx,y,z=p.T
    x=np.abs(sx)
    t,u,q=eye_polar(x,z)
    w=wave(sx,y,z)
    fine=wave(sx*5.72,y*6.46,z*6.41)
    base=mix([148,115,83],[88,83,75],smooth(-3.8,3.25,z+.16*w))
    base=mix(base,[49,50,51],g(x,2.056)*smooth(.968,4.9,z))
    base=mix(base,[188,154,113],.743*blob(x-5.38,z+2.499,1.99,1.821))
    base=mix(base,[222,213,204],smooth(-3.84,-5.09,z)*g(x,3.135))
    side=optics.color(xyz(-x,y,z),3270)*col([1.051,1.001,.931])
    cover=smooth(3.71,5.635,x)*smooth(1.704,-.396,y)*smooth(5.6,3.393,z)
    base=mix(base,side,cover*.877)
    primary=optics.color(p)
    relaxed=optics.color(p,3259)
    blend=smooth(.27,1.67,q)*smooth(5.8,3.96,x)
    primary=mix(primary,relaxed,.263*blend)
    secondary=optics.color(p,3261)
    # Keep the brow bars, asymmetric tear markings, cheek crescents and
    # whisker dots in the same photograph without blending different expressions.
    local=smooth(4.07,5.243,x)*smooth(1.0,2.01,q)
    photo=mix(primary,secondary,.293*local)
    light=photo.mean(1)
    photo+=((light-127)*.036)[:,None]
    photo=photo*col([1.014,1.014,1.012])+col([1.1,.63,.17])
    # Preserve the two distinct lines below the eye while excluding the iris.
    lash=smooth(1.181+.011*np.clip(u,-1,1),1.032,q)
    bare=mix([53,38,33],[37,30,35],smooth(.212,-.44,u))
    photo=mix(photo,bare,lash*.87)
    inner=g(x-1.566-.132*(z+.731),.213+.028*w)*g(z+.937,.727)
    photo=mix(photo,[43,27,26],.701*inner)
    edge=g(z-.429-.168*(x-3.74)+.031*fine,.122)*g(x-4.074,.889)
    photo=mix(photo,[70,55,47],.406*edge)
    # Exclude the photographed nose from the fur at its edges. The leather is
    # modelled separately and sits forward of the pads in the three-quarter view.
    nose=smooth(1.323,.874,x)*smooth(-2.04,-2.517,z)*smooth(-4.201,-3.672,z)
    pad=mix([111,86,71],[221,208,189],smooth(-2.496,-3.023,z))
    pad=mix(pad,[61,47,39],g(x-.853,.157)*g(z+2.631,.264))
    pad=mix(pad,[144,129,122],g(x,.151)*smooth(-3.107,-3.557,z))
    # Fine broken markings flank the bridge before the whisker pads.
    photo=mix(photo,pad,nose)
    furrow=g(x-1.106+.124*(z+2.0)+.028*fine,.108)*g(z+2.104,.311)
    photo=mix(photo,[75,49,33],(.55+.27*w)*furrow)
    photo=mix(photo,[182,163,135],.22*blob(x-.213,z+1.533,.976,.973))
    cheek=blob(x-3.645,z+2.219,1.307,1.034)
    photo=mix(photo,secondary,cheek*.584)
    photo=mix(photo,[162,158,146],.347*cheek)
    a,b=optics.aligned(p)
    horizontal=abs(a-252)
    photo=mix(photo,[221,207,184],.428*blob(x-2.065,z+3.611,1.656,1.133))
    for row in range(3):
        axis=378.19+15.45*row+.034*(horizontal-53)+.0061*(horizontal-61)**2-1.866*sat(sx)+1.771*fine
        span=smooth(39+row*2,47+row*1.6,horizontal)*smooth(96-5*row,82-2*row,horizontal)
        line=g(b-axis,3.311+.31*row+.268*w)*span
        follicle=.611+.464*cos((horizontal-row*5.422)*.486+.563*w+.458*fine+.428*sx)
        photo=mix(photo,[39,26,20],np.minimum(.98,line*follicle*(1.119-.209*row)))
    white=smooth(-3.869,-4.661,z)*g(x,3.578)
    photo=mix(photo,[239,233,225],.491*white)
    mouth=g(x,.078)*smooth(-3.193,-3.454,z)*smooth(-4.197,-3.967,z)
    lip=g(z+3.967+.255*x-.066*x*x,.073)*g(x,1.013)
    photo=mix(photo,[65,48,46],np.maximum(.901*mouth,.724*lip))
    # Side-camera reprojection across the silhouette of the cheek.
    mask=smooth(.68,-2.422,y)*smooth(6.849,4.461,x)
    mask+=smooth(.7,-1.18,y)*smooth(6.634,4.193,x)*smooth(2.646,4.64,z)
    sampled=mix(base,photo,sat(mask))
    sampled+=blob(x-4.309,z+2.146,1.289,1.254)[:,None]*col([9,11,11])*smooth(-1,-3.21,y)[:,None]
    # The dark lid ends in an ivory lower crescent and a thin tear track.
    crescent=g(q-1.261,.17+.041*w+.026*fine)*smooth(-.15,-.86,u)
    sampled=mix(sampled,[234,226,210],.431*crescent*smooth(-3.68,-4.872,y))
    sampled=mix(sampled,[49,29,25],.766*blob(x-1.435-.22*(z+1.281),z+1.398,.104,.51)*smooth(-3.68,-4.872,y))
    sampled=mix(sampled,[194,151,108],.327*blob(x-3.787,z+2.345,2.219,1.035)*smooth(0,-4.625,y))
    streak=z+3.037-.472*(x-3.425)-.098*w-.066*fine
    sampled=mix(sampled,[213,188,147],.396*g(streak,.564)*g(x-4.31,1.71)*smooth(0,-4.135,y))
    sampled=mix(sampled,[76,72,66],.389*blob(x-3.876,z-3.809,1.756,1.273)*smooth(-.46,-3.58,y))
    # Ash and oat patches on the cheeks follow the coat underneath.
    flank=smooth(2.73,4.86,x)*smooth(2.8,.75,y)
    cheek_arch=z+2.91-.184*(x-3.526)-.071*fine+.166*w
    sampled=mix(sampled,[141,137,127],flank*.397*g(z+.419,2.921))
    sampled=mix(sampled,[211,193,163],.389*g(cheek_arch,.572)*flank)
    sampled=mix(sampled,[113,91,71],.315*g(cheek_arch+.648,.47)*flank)
    sampled=mix(sampled,[217,208,201],.67*blob(x-3.505,z+4.71,1.453,.698)*smooth(0,-3.547,y))
    outer=blob(x-5.178,z+1.022,1.574,2.662)*smooth(.103,-2.1,y)
    speckle=wave(sx*11.783,y*12.411,z*10.292)
    side_silver=side*col([1.04,1.03,1.053])
    sampled=mix(sampled,side_silver,.413*outer)
    sampled+=((fine*.64+speckle*.74)*(outer*24+8*blob(x-2.663,z-2.39,2.262,1.729)))[:,None]
    jaw=smooth(-3.477,-5.431,z)*smooth(-5.452,-2.514,y)
    sampled*=1-.244*jaw[:,None]
    variation=wave(sx*3.163,z*5.43,y*3.13)
    chin_shadow=g(z+4.255-.086*variation,.227)*g(x-1.06,1.52)*smooth(-4.89,-6.18,y)
    sampled=mix(sampled,[133,116,105],.208*chin_shadow)
    granularity=smooth(1.077,2.001,q)*smooth(6.78,5.607,z)
    return sampled+((4.036*w+6.422*fine)*(.43+1.011*granularity))[:,None]

def eye_mesh(side):
    ns,nt=112,288
    rr,phi=np.meshgrid(np.linspace(.0001,1.033,ns),np.arange(nt)*2*PI/nt,indexing='ij')
    t,u=(rr*cos(phi)).ravel(),(rr*sin(phi)).ravel()
    x,z=lid_xy(t,u)
    q=rr.ravel()
    y=orbital_y(x,z,q)-.014
    v=xyz(side*x,y,z)
    f=closed_rows(ns+1,nt,side>0)
    from iris import iris as iris_color
    iris=iris_color(v,side,t,u,q)
    back=v[-nt:].copy()
    back[:,1]=-4.139
    return np.vstack([v,back]),f,np.vstack([iris,iris[-nt:]])

def eyelid(side):
    phi,th=np.meshgrid(np.arange(204)*2*PI/204,np.arange(14)*2*PI/14,indexing='ij')
    t,u=cos(phi),sin(phi)
    r=.027-.008*u-.005*t+.003*sin(5*phi+side)
    scale=1.005+r*cos(th)
    x,z=lid_xy(t*scale,u*scale)
    y=orbital_y(x,z,np.ones_like(x))-.038-r*sin(th)
    c=mix([27,21,23],[61,36,39],smooth(-.42,-1,t)*smooth(.16,-.5,u)*.78)
    c=mix(c,[104,121,128],.627*g(u+.82,.418)*g(sin(th)-.946,.314))
    v=xyz(side*x,y,z).reshape(-1,3)
    f=grid_faces(205,14,True,side>0)%len(v)
    return v,f,c.reshape(-1,3)

def nose_mesh():
    # Curved leather with a central dip and recessed, almond-shaped nostrils.
    h=np.array([0,.075,.20,.37,.58,.8,.94,1.])
    data=np.array([[.014,-7.007,-2.079],[.724,-7.143,-2.150],[.941,-7.272,-2.288],
                   [.911,-7.341,-2.425],[.698,-7.372,-2.673],[.442,-7.342,-2.893],
                   [.308,-7.254,-3.031],[.016,-7.078,-3.153]])
    n,m=100,192
    t,th=np.meshgrid(np.linspace(0,1,n),np.arange(m)*2*PI/m,indexing='ij')
    w,y,z=CubicSpline(h,data,axis=0)(t).transpose(2,0,1)
    x=w*sin(th)
    l=np.abs(x)
    z-=.073*g(x,.467)*g(t,.28)
    z+=.104*g(l-.677,.39)*g(t-.54,.21)
    v=.349*(1-cos(th))+.216*abs(sin(th))**3
    y+=v
    line=z+2.528-.517*(l-.5)+1.296*(l-.509)**2+.019*x
    nost=blob(l-.472,line,.222+.012*x,.091-.009*x)
    y+=.184*nost+.036*g(l,.048)*smooth(.28,.71,t)
    y-=.035*blob(l-.563,line-.166,.24,.077)
    border=np.maximum(np.maximum(smooth(.159,.075,t),smooth(.744,.94,t)),smooth(.751,.992,abs(sin(th))))
    c=mix([140,72,66],[185,121,110],.93*blob(x,z+2.29,.54,.209))
    c=mix(c,[117,55,51],.55*g(l,.042)*smooth(-2.4,-3,z))
    c=mix(c,[62,38,31],smooth(.019,.701,border))
    c=mix(c,[32,19,21],smooth(.082,.497,nost))
    c+=(wave(x*34,z*33,y*33)*10.7)[:,:,None]
    # The bridge ends in a small triangular nose pad, just above the pale muzzle.
    z=-2.221+(z+2.115)*1.238-.023*g(x,.172)*smooth(.317,.018,t)+.032*g(x,.526)*g(t,.263)
    z+=.047*blob(l-.632,t-.139,.236,.159)-.044*g(l,.319)*g(t-.177,.141)
    x*=1.021+.085*g(t-.342,.168)-.103*g(t-.591,.087)+.068*g(t-.788,.102)
    y+=.016+.031*g(l,.073)+.022*sin(2*x)
    y+=.038*g(t,.182)+.017*g(t-1,.19)-.029*blob(l-.651,t-.29,.224,.128)
    z+=.017*x-.014*g(t-.484,.139)*g(l-.553,.234)-.038*g(t-.731,.149)*g(l-.352,.179)
    pores=.5*wave(x*22.7,z*22.3,y*16.9)+.5*wave(x*41.4,z*37.2,y*40.5)
    y+=.012*pores
    pos=xyz(x,y,z).reshape(-1,3)
    surface=optics.color(pos)*col([.944,.973,.995])
    c=mix(c.reshape(-1,3),surface,.504)
    contour=smooth(.805,.961,t)*.523+smooth(.873,.992,abs(sin(th)))*.402
    c=mix(c,[50,27,29],sat(contour+.41*g(t-.126,.087)).ravel())
    grain=wave(x*61.1,z*56.9,y*54.2)
    c=mix(c,[193,129,124],.319*blob(x,z+2.938,.391,.274).ravel())
    edge=smooth(.561,.673,t)*smooth(.957,.819,t)*smooth(.258,.401,l)
    c=mix(c,[61,30,34],.723*edge.ravel())
    c+=(pores*9.41+grain*9.62).reshape(-1,1)
    return pos,closed_rows(n,m,True),c
