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
ORIGIN = np.array([1.19,-20.18,26.25], 'f')
HEAD_ANGLES=(-13.3,5.8,32)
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
EX=2.826
EW=1.18
def eye_polar(x,z):
    t=(x-EX)/EW
    h=z-.174*t+.088*t*t-.083*t**3*g(t,.98)
    u=h/np.where(h>0,.883,1.046) / (1-.168*np.minimum(1,t*t))
    return t,u,sqrt(t*t+u*u)

def lid_xy(t,u):
    z=.174*t-.088*t*t+.083*t**3*g(t,.98)+u*np.where(u>0,.883,1.046)*(1-.168*np.minimum(1,t*t))
    return EX+EW*t,z

def orbital_y(x,z,q):
    return -5.612+.186*(x-EX)-.019*z +.409*q*q+.075*q**4

def frontal_eye(x,z,q):
    return orbital_y(x,z,np.minimum(1.28,q))-.078*g(q-1.055,.087)

def skull_field(sx,y,z):
    x=np.abs(sx)
    d=ell(x,y,z,(0,.33,.45),(6.61,5.67,5.78))
    def add(c,r,k,angle=0):
        nonlocal d
        d=smin(d,ell(x,y,z,c,r,angle),k)
    add((3.04,-1.34,-1.15),(3.66,3.86,3.68),1.42)
    add((2.45,-3.37,.16),(2.75,1.84,3.16),.87)
    add((2.89,-3.03,1.27),(2.78,2.14,1.96),.82)
    add((0,-1.66,-2.38),(4.94,3.53,2.59),1.14)
    add((0,-3.73,-3.44),(3.16,2.06,1.69),.74)
    add((0,-4.866,-4.34),(2.352,1.628,1.134),.595)
    add((0,-5.145,-1.27),(1.126,1.076,2.172),.596,-27)
    add((0,-6.002,-2.225),(1.115,1.035,.86),.44)
    add((1.316,-5.366,-3.149),(1.754,1.847,1.37),.435,5)
    d=smin(d,ell(x,y,z,(0,-5.905,-3.145),(.59,1.005,.72)),.11)
    t,u,q=eye_polar(x,z)
    mask=smooth(2.02,1.15,q)*smooth(-2.72,-3.74,y)
    to_front=frontal_eye(x,z,q)+.48*smooth(1.01,.85,q)-y
    d=d*(1-mask)+mask*to_front
    # Shallow tear trough below the inner canthus, and a soft cheek ridge.
    d+=smooth(-3.55,-4.94,y)*(.096*blob(x-1.445+.14*z,z+.99,.27,.66)
                             -.059*blob(x-3.38,z+1.87,1.58,.66))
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

# Photogrammetric colour correspondences on the frontal reference at 108.5 seconds.
# A shallow warp accounts for perspective around the nose and the slight camera roll.
REF=np.asarray(Image.open(BASE/'refs/3255.png').convert('RGB'),dtype='f')
def reference(x,z):
    xx=x*15.52*(1+.077*g(z+2.8,1.65)*g(x,2.8))
    u=234.25+xx-1.03*np.maximum(z,0)-.134*x*x
    v=269.7-z*16.56+.815*x-.54*g(z,1.5)-.116*z*z
    return np.stack([map_coordinates(REF[:,:,i],[v,u],order=1,mode='nearest') for i in range(3)],axis=-1)

def face_color(p):
    sx,y,z=p.T
    x=np.abs(sx)
    w=wave(sx,y,z)
    t,u,q=eye_polar(x,z)
    color=mix([131,112,91],[74,71,63],smooth(-3.8,4.25,z+.33*w))
    color=mix(color,[46,45,43],.73*g(x,2.82)*smooth(-.3,3,z))
    color=mix(color,[183,145,98],.68*blob(x-5,z+1.87,2.35,2.14))
    isface=smooth(-.16,-3.56,y)
    # The black tipping is interleaved with warm fawn undercoat.
    base=mix([149,121,90],[116,101,82],smooth(-2.4,2,z))
    base=mix(base,[216,186,146],blob(x-4.61,z+2.65,2.18,.98)*.86)
    base=mix(base,[112,89,68],.83*g(z+2.27-.29*(x-3.5)-.07*w,.35)*smooth(2.49,3.82,x))
    base=mix(base,[79,59,41],.7*blob(x-3.13,z+1.72,1.71,.59))
    base=mix(base,[191,159,115],.83*blob(x-.28,z+1.44,1.66,1.95))
    base=mix(base,[107,85,62],.89*blob(x,z+.27,1.035,1.45))
    # Broad central blaze with two slim cinnamon-black pencils rising from the eyes.
    central=g(x,1.02+.37*sat(z*.41)+.4*sat(z-3)+.16*w)*smooth(-.34,1.59,z)
    base=mix(base,[50,42,34],central*.99)
    base=mix(base,[79,71,60],smooth(1.8,5.92,z)*.76)
    track=1.376+.229*z+.055*w
    base=mix(base,[226,196,148],g(x-track+.34,.367)*smooth(-.29,.95,z)*smooth(4.93,2.41,z)*.93)
    base=mix(base,[71,45,29],g(x-track,.186+.048*sat(z-1))*smooth(.28,1.08,z)*smooth(4.74,2.62,z))
    # Dark tear line and the broken white ring beneath the eye.
    base=mix(base,[231,204,164],g(q-1.16,.32)*(.3+.67*smooth(.5,-.4,u)))
    base=mix(base,[86,57,38],g(z-.26*(x-3.5)-.02*w,.17)*smooth(3.71,4.22,x)*smooth(5.83,4.15,x))
    tear=g(x-1.68-.32*(z+.8)-.037*w,.18+.14*sat(1.7+z))*smooth(.06,-.54,z)*smooth(-2.68,-1.38,z)
    base=mix(base,[67,39,26],tear*.95)
    base=mix(base,[241,223,197],smooth(-2.48,-4.42,z)*g(x,3.99))
    base=mix(base,[224,192,147],blob(x-1.72,z+3.09,1.23,.91)*.82)
    photo=reference(sx,z)
    photo=photo*col([.96,.905,.803])+col([3,2,1])
    strength=.69*smooth(1.01,1.45,q)*smooth(6.47,5.28,x)*smooth(-4.95,-3.88,z)*smooth(5.8,4.6,z)
    strength*=1-.97*blob(x,z+2.85,1.3,1.03)
    base=mix(base,photo,strength)
    base=mix(base,[52,42,33],central*.55)
    base=mix(base,[65,36,22],g(x-track,.167+.042*sat(z-1))*smooth(.158,.878,z)*smooth(4.425,2.1,z))
    base=mix(base,[46,28,21],tear*.935)
    base=mix(base,[74,49,32],.77*g(x-1.219-.271*(z+1.347),.154)*g(z+1.74,.761))
    base=mix(base,[101,72,49],.73*g(x,1.14)*g(z+2.03,.353))
    base=mix(base,[58,36,21],.6*blob(x-.737,z+2.41,.362,.447))
    base=mix(base,[77,59,42],.47*blob(x-3.338,z+1.868,1.36,.483))
    base=mix(base,[243,221,185],g(q-1.334,.229)*smooth(.11,-.663,u)*.988)
    # Whisker pads are warm ivory with three arched rows of root marks.
    for i in range(3):
        xx=x-1.44
        center=-2.975-.333*i-.119*xx-.104*xx*xx+.021*w
        line=g(z-center,.1+.007*i)*smooth(.74,1.14,x)*smooth(2.76-.045*i,2.16,x)
        base=mix(base,[55,34,24],line*(1.06-.143*i)*(.76+.24*cos(x*17+i)))
    outline=np.clip(1.119-.104*u-.091*t,1.055,1.332)
    base=mix(base,[37,24,21],smooth(outline+.165,1.017,q)*.93)
    base=mix(base,[19,13,18],smooth(outline+.027,1.025,q))
    base=mix(base,[32,20,18],blob(t+.882,u+.502,.329,.247)*smooth(1.41,1.11,q))
    base=mix(base,[72,43,34],g(x,.14)*smooth(-2.75,-3.13,z)*smooth(-4.1,-3.75,z))
    color=mix(color,base,isface)
    color=mix(color,[225,217,206],smooth(-3.88,-4.91,z)*smooth(-2.4,-5.44,y)*g(x,3.45))
    color=mix(color,[146,119,96],.434*blob(x,z+4.184,1.399,.237)*isface)
    return color + (6.6*w+2.4*wave(sx*3,y*4,z*3))[:,None]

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
    dx=x-EX+.102-side*.038
    dz=z-.071
    a=np.arctan2(dz,dx)
    r=sqrt((dx/1.155)**2+(dz/1.137)**2)
    rp=sqrt((dx/.608)**2+(dz/.715)**2)
    fibers=sin(a*139+2.61*r+sin(43*a)*1.5)*.4+sin(a*78+1.61*sin(a*22)+5.1*r)*.3+sin(211*a+1.11*sin(7*r))*.3
    flecks=wave(r*8,sin(a)*17,cos(a)*17)
    flecks2=wave(r*6,sin(a)*5,cos(a)*5)
    iris=mix([71,93,88],[155,184,173],smooth(.447,.804,r+.069*fibers))
    iris=mix(iris,[186,181,135],.387*g(r-.67,.068)*sat(.48+flecks2))
    iris=mix(iris,[90,130,128],.38*(1-smooth(.62,.89,r)))
    iris+=(fibers*24+flecks*13+flecks2*11)[:,None]
    iris=mix(iris,[26,45,48],smooth(.855,1.005,r+.014*fibers))
    iris=mix(iris,[34,25,25],smooth(.967,1.018,r))
    iris=mix(iris,[16,38,39],smooth(1.15,.987,rp+.033*fibers))
    iris=mix(iris,[7,11,17],smooth(1.014,.975,rp))
    iris+=smooth(-.24,.743,u)[:,None]*col([11,15,20])
    iris*=((1-.618*smooth(.194,.997,u))*(1-.39*smooth(.79,1,q)))[:,None]
    back=v[-nt:].copy()
    back[:,1]=-4.139
    return np.vstack([v,back]),f,np.vstack([iris,iris[-nt:]])

def eyelid(side):
    phi,th=np.meshgrid(np.arange(204)*2*PI/204,np.arange(14)*2*PI/14,indexing='ij')
    t,u=cos(phi),sin(phi)
    r=.055+.006*u-.013*t
    scale=1.005+r*cos(th)
    x,z=lid_xy(t*scale,u*scale)
    y=orbital_y(x,z,np.ones_like(x))-.044-r*sin(th)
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
    nost=blob(l-.492,line,.204,.119)
    y+=.177*nost+.039*g(l,.038)*smooth(.28,.71,t)
    y-=.035*blob(l-.563,line-.166,.24,.077)
    border=np.maximum(np.maximum(smooth(.159,.075,t),smooth(.744,.94,t)),smooth(.751,.992,abs(sin(th))))
    c=mix([132,68,57],[174,107,95],.93*blob(x,z+2.29,.54,.209))
    c=mix(c,[117,55,51],.55*g(l,.042)*smooth(-2.4,-3,z))
    c=mix(c,[60,34,28],smooth(.013,.612,border))
    c=mix(c,[32,19,21],smooth(.082,.497,nost))
    c+=(wave(x*34,z*33,y*33)*10.7)[:,:,None]
    pos=xyz(x,y,z).reshape(-1,3)
    return pos,closed_rows(n,m,True),c.reshape(-1,3)
