"""Geometry and coat patterns in centimetres. X left paw, -Y forward, Z up."""
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes
from PIL import Image

BASE = Path(__file__).resolve().parent
F32 = np.float32
PI = np.pi
sin, cos, sqrt, exp = np.sin, np.cos, np.sqrt, np.exp
ORIGIN = np.array([1.19,-20.18,19.60], 'f')
HEAD_ANGLES=(-10.6,3.5,37.5)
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
EX=2.791
EW=1.105
def lid_axis(t):
    u=np.clip(t,-1,1)
    return -.077+.076*t+.212*u**3-.088*u*u

def lid_radius(t,above):
    w=np.clip(t,-1,1)
    return (1-.089*w*w)*np.where(above,.947-.192*w,1.075+.151*w)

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
    r=np.minimum(2.96,a*a+z*z)
    return -5.804+.192*a-.055*z+.346*r+.045*r*r

def frontal_eye(x,z,q):
    scale=np.minimum(1,1.047/np.maximum(.001,q))
    return orbital_y(EX+(x-EX)*scale,z*scale,q)-.063*g(q-1.058,.111)

def skull_field(sx,y,z):
    x=np.abs(sx)
    d=ell(x,y,z,(0,.43,.45),(6.91,5.941,5.68))
    def add(c,r,k,angle=0):
        nonlocal d
        d=smin(d,ell(x,y,z,c,r,angle),k)
    add((2.50,-1.47,2.368),(3.811,3.832,3.461),1.34)
    add((3.106,-1.49,-.55),(3.71,3.957,3.566),1.41)
    add((3.766,-2.153,-1.356),(2.646,3.34,2.485),1.111)
    add((2.478,-3.548,.146),(2.834,1.818,3.167),.883)
    add((2.923,-3.41,1.448),(2.893,2.15,1.925),.886)
    add((0,-1.68,-2.2),(5.126,3.72,2.604),1.055)
    add((0,-3.88,-3.41),(3.472,2.136,1.57),.74)
    add((0,-5.235,-4.531),(1.773,1.579,.907),.368)
    add((0,-5.387,-1.445),(1.129,1.108,2.605),.568,-21)
    add((0,-6.135,-2.815),(1.211,1.106,.949),.406)
    add((1.421,-5.793,-3.515),(1.816,1.663,1.239),.318,3)
    d=smin(d,ell(x,y,z,(0,-6.209,-3.54),(.546,.996,.652)),.192)
    t,u,q=eye_polar(x,z)
    mask=smooth(1.669,1.106,q)*smooth(-2.842,-3.814,y)
    to_front=frontal_eye(x,z,q)+.48*smooth(1.01,.85,q)-y
    d=d*(1-mask)+mask*to_front
    # Shallow tear trough below the inner canthus, and a soft cheek ridge.
    d+=smooth(-3.55,-4.94,y)*(.139*blob(x-1.508-.203*(z+.824),z+1.373,.24,.836)
                             -.097*blob(x-3.38,z+1.882,1.527,.68))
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

# Front fur colour is anchored to aligned frames in the video. Image samples
# near the orbital boundary are excluded to keep the iris on its own surface.
PHOTOS={i:np.asarray(Image.open(BASE/'revision'/f'r{i}.png').convert('RGB'),dtype='f') for i in (1301,3255,1140,1980)}
def ref(i,x,y):
    return np.stack([map_coordinates(PHOTOS[i][:,:,j],[y,x],order=1,mode='nearest') for j in range(3)],axis=-1)

def sample_coat(sx,z):
    x=abs(sx)
    # Projection on the camera-facing reference plane, centred on the eyes.
    u=31.36*sx*(1-.061*smooth(3.83,7.33,x))
    dz=-31.21*z
    vertex=ref(1301,249.5+u,288+dz)*col([.994,.955,.889])
    close=ref(3255,252+u*.952-13*smooth(.3,5.81,z),289+dz*.982)*col([1.031,.959,.832])
    # Mirror the near half of the 38 s view to avoid its cropped edge.
    warm=ref(1140,253-abs(u)*.989,286+dz+.058*abs(sx))*col([1.345,1.374,1.412])
    hi=ref(1980,247+u*1.067,275+dz-.085*u)
    hi=np.clip(hi*col([2.03,2.19,2.37])+col([13,12,14]),0,230)
    c=.516*vertex+.342*close+.142*warm
    forehead=smooth(.68,1.69,z)*smooth(6.161,4.656,z)*smooth(5.76,3.33,x)
    c=mix(c,hi,.29*forehead)
    return c

def face_color(p):
    sx,y,z=p.T
    x=np.abs(sx)
    w=wave(sx,y,z)
    grain=wave(sx*4.56,y*4.72,z*4.76)
    t,u,q=eye_polar(x,z)
    color=mix([141,118,88],[92,82,68],smooth(-3.88,3.683,z+.25*w))
    color=mix(color,[58,58,54],g(x,3.05)*smooth(-.6,4.502,z))
    color=mix(color,[188,153,113],.646*blob(x-5.49,z+2.46,2.19,1.769))
    face=smooth(.74,-3.228,y)
    base=mix([153,128,101],[118,106,89],smooth(-3.69,3.36,z))
    observed=sample_coat(sx,z)
    matte=smooth(1.04,1.258,q)*smooth(6.752,5.451,x)*smooth(-5.026,-4.082,z)*smooth(6,4.337,z)
    matte*=1-.994*blob(x,z+3.243,1.132,.663)
    base=mix(base,observed,.984*matte)
    # The two lines stand almost upright. Their inner edges are creamy buff.
    track=1.648+.085*z+.018*z*z+.036*w+.018*grain+.026*np.sign(sx)
    bar=smooth(.574,1.095,z)*smooth(3.823,2.368,z)
    base=mix(base,[219,195,148],g(x-track+.389,.295)*bar*.883)
    base=mix(base,[37,24,17],g(x-track,.153+.036*sat(z-1))*bar)
    stripe=g(x,.674+.216*z.clip(0,5.672)+.143*w+.083*grain)
    base=mix(base,[39,43,46],stripe*smooth(-.28,1.937,z)*.268)
    base=mix(base,[56,54,47],.419*blob(x,z-4.454,2.165,1.122))
    base=mix(base,[163,155,137],.556*blob(x,z+1.163,.967,1.047))
    base=mix(base,[209,191,158],.332*blob(x-1.254,z+.879,.451,1.719))
    base=mix(base,[123,129,124],.376*blob(x-3.343,z-1.772,1.723,1.007))
    # Graduated cheek crescents sweep from the nose to the ear bases.
    cheek=z+2.827-.402*(x-3.75)-.067*(x-3.75)**2-.066*w
    crescent=smooth(2.029,3.89,x)*smooth(7.13,5.463,x)
    base=mix(base,[233,201,157],.919*crescent*g(cheek,.61))
    base=mix(base,[116,103,79],.449*crescent*g(cheek-.674,.487))
    base=mix(base,[122,92,66],.613*g(z-.157*(x-3.2)-.075*w,.175)*smooth(3.429,4.321,x))
    # Pale sockets, heavy lower kohl and long inner tear tracks.
    ivory=g(q-1.305,.288+.034*w)*smooth(.869,-.457,u)
    base=mix(base,[254,237,198],.998*ivory)
    inner=blob(x-1.212,z+.09,.44,1.541)
    base=mix(base,[231,204,159],inner*.789)
    line_width=.107+.204*sat((z+2.578)*.662)
    tear=g(x-1.581-.194*(z+.677)-.043*w,line_width)*smooth(.116,-.747,z)*smooth(-2.853,-1.318,z)
    base=mix(base,[48,31,27],tear*.896)
    base=mix(base,[34,21,23],blob(x-1.687,z+.773,.343,.375))
    base=mix(base,[112,84,59],.512*g(x-1.025-.32*(z+2.387),.121)*g(z+2.346,.717))
    outline=np.clip(1.058-.215*u-.052*t,1.001,1.254)
    base=mix(base,[71,60,48],smooth(outline+.093,1.005,q)*.703)
    base=mix(base,[27,21,24],smooth(outline+.017,1.003,q))
    base=mix(base,[73,56,46],.71*blob(x-4.045,z-.531,.508,.097))
    # Project the dark nose outline and rows of follicles onto the whisker pads.
    base=mix(base,[104,82,59],.822*blob(x,z+2.667,1.311,.391))
    base=mix(base,[51,33,28],.694*blob(x-.893,z+2.882,.311,.375))
    base=mix(base,[243,219,184],.806*blob(x-1.571,z+3.715,1.838,1.127))
    for i in range(3):
        xx=x-1.545
        axis=-3.163-.338*i+.034*xx-.088*xx**2+.025*w+.036*grain
        line=g(z-axis,.133+.008*i)*smooth(.953,1.36,x)*smooth(2.982-.09*i,2.218,x)
        base=mix(base,[60,36,22],line*(1.103-.119*i)*(.775+.258*cos(15.932*x+i)))
    base=mix(base,[232,224,209],smooth(-4.011,-4.812,z)*g(x,3.662))
    base=mix(base,[62,40,35],g(x,.152)*smooth(-3.242,-3.662,z)*smooth(-4.435,-4.071,z))
    color=mix(color,base,face)
    mottling=(1+3.242*smooth(.642,2.122,z)*smooth(5.866,3.177,z)*face)
    return color+((5.107*w+4.49*grain)*mottling)[:,None]

def eye_mesh(side):
    ns,nt=112,288
    rr,phi=np.meshgrid(np.linspace(.0001,1.033,ns),np.arange(nt)*2*PI/nt,indexing='ij')
    t,u=(rr*cos(phi)).ravel(),(rr*sin(phi)).ravel()
    x,z=lid_xy(t,u)
    q=rr.ravel()
    y=orbital_y(x,z,q)-.009
    v=xyz(side*x,y,z)
    f=closed_rows(ns+1,nt,side>0)
    # Slight inwards convergence and upwards gaze.
    dx=x-EX+.047-side*.021
    dz=z-.114
    a=np.arctan2(dz,dx)
    r=sqrt((dx/1.148)**2+(dz/1.156)**2)
    rp=sqrt((dx/.463)**2+(dz/.604)**2)
    fibers=sin(a*139+2.61*r+sin(43*a)*1.5)*.4+sin(a*78+1.61*sin(a*22)+5.1*r)*.3+sin(211*a+1.11*sin(7*r))*.3
    flecks=wave(r*8,sin(a)*17,cos(a)*17)
    flecks2=wave(r*6,sin(a)*5,cos(a)*5)
    iris=mix([60,92,95],[142,170,162],smooth(.373,.759,r+.065*fibers))
    iris=mix(iris,[181,187,147],.262*g(r-.636,.096)*sat(.48+flecks2))
    iris=mix(iris,[96,147,149],.335*(1-smooth(.62,.89,r)))
    iris+=(fibers*20+flecks*13+flecks2*10)[:,None]
    iris=mix(iris,[32,46,57],smooth(.855,1.019,r+.017*fibers))
    iris=mix(iris,[34,25,25],smooth(.967,1.018,r))
    iris=mix(iris,[16,38,39],smooth(1.15,.987,rp+.033*fibers))
    iris=mix(iris,[4,11,19],smooth(1.014,.975,rp))
    iris+=smooth(-.33,.743,u)[:,None]*col([6,16,24])
    iris*=((1-.659*smooth(.11,.997,u))*(1-.315*smooth(.845,1,q)))[:,None]
    back=v[-nt:].copy()
    back[:,1]=-4.139
    return np.vstack([v,back]),f,np.vstack([iris,iris[-nt:]])

def eyelid(side):
    phi,th=np.meshgrid(np.arange(204)*2*PI/204,np.arange(14)*2*PI/14,indexing='ij')
    t,u=cos(phi),sin(phi)
    r=.028-.013*u-.004*t
    scale=1.005+r*cos(th)
    x,z=lid_xy(t*scale,u*scale)
    y=orbital_y(x,z,np.ones_like(x))-.038-r*sin(th)
    c=mix([22,13,17],[64,37,33],smooth(-.42,-1,t)*smooth(.16,-.5,u)*.71)
    v=xyz(side*x,y,z).reshape(-1,3)
    f=grid_faces(205,14,True,side>0)%len(v)
    return v,f,c.reshape(-1,3)

def nose_mesh():
    # Curved leather with a central dip and recessed, almond-shaped nostrils.
    h=np.array([0,.075,.20,.37,.58,.8,.94,1.])
    data=np.array([[.014,-7.007,-2.079],[.724,-7.143,-2.150],[.941,-7.272,-2.288],
                   [.911,-7.341,-2.425],[.698,-7.372,-2.673],[.39,-7.332,-2.894],
                   [.234,-7.224,-3.034],[.017,-7.123,-3.146]])
    n,m=100,192
    t,th=np.meshgrid(np.linspace(0,1,n),np.arange(m)*2*PI/m,indexing='ij')
    w,y,z=CubicSpline(h,data,axis=0)(t).transpose(2,0,1)
    x=w*sin(th)
    l=np.abs(x)
    z-=.056*g(x,.537)*g(t,.28)
    z+=.104*g(l-.677,.39)*g(t-.54,.21)
    v=.349*(1-cos(th))+.216*abs(sin(th))**3
    y+=v
    line=z+2.528-.31*(l-.5)+1.92*(l-.486)**2
    nost=blob(l-.509,line,.181,.101)
    y+=.177*nost+.039*g(l,.038)*smooth(.28,.71,t)
    y-=.035*blob(l-.563,line-.166,.24,.077)
    border=np.maximum(np.maximum(smooth(.159,.075,t),smooth(.744,.94,t)),smooth(.751,.992,abs(sin(th))))
    c=mix([140,72,66],[185,121,110],.93*blob(x,z+2.29,.54,.209))
    c=mix(c,[117,55,51],.55*g(l,.042)*smooth(-2.4,-3,z))
    c=mix(c,[62,38,31],smooth(.019,.701,border))
    c=mix(c,[32,19,21],smooth(.082,.497,nost))
    c+=(wave(x*34,z*33,y*33)*10.7)[:,:,None]
    # The bridge ends in a small triangular nose pad, just above the pale muzzle.
    z=-2.573+(z+2.115)*1.156-.021*g(x,.172)*smooth(.317,.018,t)+.074*g(x,.526)*g(t,.263)
    z+=.071*blob(l-.638,t-.141,.231,.117)-.064*g(l,.31)*g(t-.183,.116)
    x=x*.958
    y=y-.289
    pos=xyz(x,y,z).reshape(-1,3)
    return pos,closed_rows(n,m,True),c.reshape(-1,3)
