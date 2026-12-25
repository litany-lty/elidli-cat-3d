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
EX=2.773
EW=1.064
def lid_axis(t):
    u=np.clip(t,-1,1)
    return -.053+u*(.17+u*(.085+u*(.112+u*(-.043+.146*u))))

def lid_radius(t,above):
    w=np.clip(t,-1,1)
    return .862+w*(-.036+w*(.032-.042*w))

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
    return -5.804+.211*a-.036*z+.326*r+.029*r*r

def frontal_eye(x,z,q):
    scale=np.minimum(1,1.038/np.maximum(.001,q))
    t,u,_=eye_polar(x,z)
    a,b=lid_xy(t*scale,u*scale)
    return orbital_y(a,b,q)-.073*g(q-1.065,.117)

def skull_field(sx,y,z):
    x=np.abs(sx)
    d=ell(x,y,z,(0,.43,.45),(6.87,5.941,5.75))
    def add(c,r,k,angle=0):
        nonlocal d
        d=smin(d,ell(x,y,z,c,r,angle),k)
    add((2.50,-1.37,2.368),(3.773,3.765,3.494),1.37)
    add((3.106,-1.398,-.67),(3.749,3.813,3.656),1.38)
    add((3.869,-2.129,-1.593),(2.783,3.058,2.547),1.327)
    add((2.478,-3.424,.146),(2.721,1.689,3.147),.867)
    add((2.762,-3.496,1.363),(2.797,2.23,1.802),.928)
    add((0,-1.68,-2.2),(5.357,3.698,2.857),1.048)
    add((0,-3.762,-3.123),(3.977,2.115,2.006),1.251)
    add((0,-4.913,-4.61),(1.792,1.653,1.133),.619)
    add((0,-5.291,-1.334),(1.146,1.044,2.683),.637,-18)
    add((0,-5.903,-2.628),(1.16,1.126,.937),.457)
    add((1.527,-5.515,-3.452),(1.865,1.616,1.162),.537,5)
    d=smin(d,ell(x,y,z,(0,-5.976,-3.335),(.588,1.061,.611)),.184)
    t,u,q=eye_polar(x,z)
    mask=smooth(1.571,1.096,q)*smooth(-2.842,-3.814,y)
    to_front=frontal_eye(x,z,q)+.48*smooth(1.015,.864,q)-y
    d=d*(1-mask)+mask*to_front
    # Shallow tear trough below the inner canthus, and a soft cheek ridge.
    d+=smooth(-3.55,-4.94,y)*(.134*blob(x-1.411-.207*(z+.824),z+1.373,.203,.841)
                             -.117*blob(x-3.25,z+1.617,1.377,.5)
                             +.133*blob(x-2.498,z+3.383,.801,.883)
                             -.158*blob(x-2.672,z-1.176,1.18,.474))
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
    cover=smooth(4.225,5.911,x)*smooth(1.51,-.51,y)*smooth(5.6,3.393,z)
    base=mix(base,side,cover*.925)
    primary=optics.color(p)
    secondary=optics.color(p,3261)
    # Keep the brow bars, asymmetric tear markings, cheek crescents and
    # whisker dots in the same photograph without blending different expressions.
    local=smooth(4.07,5.243,x)*smooth(1.0,2.01,q)
    photo=mix(primary,secondary,.293*local)
    light=photo.mean(1)
    photo+=((light-127)*.094)[:,None]
    photo=photo*col([.994,1.013,1.023])+col([.4,.5,1.11])
    # Preserve the two distinct lines below the eye while excluding the iris.
    lash=smooth(1.217,1.038,q)
    bare=mix([53,38,33],[37,30,35],smooth(.212,-.44,u))
    photo=mix(photo,bare,lash*.851)
    inner=g(x-1.566-.132*(z+.731),.213+.028*w)*g(z+.937,.727)
    photo=mix(photo,[43,27,26],.701*inner)
    edge=g(z-.62-.077*(x-3.74)+.033*fine,.083)*g(x-4.251,.844)
    photo=mix(photo,[68,52,39],.443*edge)
    # Exclude the photographed nose from the fur at its edges. The leather is
    # modelled separately and sits forward of the pads in the three-quarter view.
    nose=smooth(1.265,.83,x)*smooth(-2.04,-2.517,z)*smooth(-4.201,-3.672,z)
    pad=mix([109,86,73],[219,203,184],smooth(-2.496,-3.064,z))
    pad=mix(pad,[78,58,49],g(x-.807,.127)*g(z+2.631,.239))
    pad=mix(pad,[116,103,103],g(x,.194)*smooth(-3.107,-3.557,z))
    photo=mix(photo,pad,nose)
    cheek=blob(x-3.645,z+2.219,1.307,1.034)
    photo=mix(photo,secondary,cheek*.584)
    photo=mix(photo,[162,158,146],.347*cheek)
    a,b=optics.aligned(p)
    horizontal=abs(a-252)
    photo=mix(photo,[222,206,179],.413*blob(x-2.151,z+3.611,1.599,1.105))
    for row in range(3):
        axis=378.72+15.851*row+.036*(horizontal-53)+.0041*(horizontal-61)**2-.83*sat(sx)+.722*fine
        span=smooth(39+row*2,48+row*1.6,horizontal)*smooth(98-5*row,83-2*row,horizontal)
        line=g(b-axis,3.819+.21*row)*span
        follicle=.681+.304*cos((horizontal-row*5.556)*.429+.139*w)
        photo=mix(photo,[41,26,17],line*follicle*(1.127-.211*row))
    white=smooth(-3.944,-4.779,z)*g(x,3.561)
    photo=mix(photo,[233,226,219],.378*white)
    mouth=g(x,.079)*smooth(-3.146,-3.471,z)*smooth(-4.136,-3.967,z)
    photo=mix(photo,[66,50,54],mouth)
    # Side-camera reprojection across the silhouette of the cheek.
    mask=smooth(.68,-2.422,y)*smooth(6.849,4.461,x)
    mask+=smooth(.7,-1.18,y)*smooth(6.634,4.193,x)*smooth(2.646,4.64,z)
    sampled=mix(base,photo,sat(mask))
    sampled+=blob(x-4.309,z+2.146,1.289,1.254)[:,None]*col([9,11,11])*smooth(-1,-3.21,y)[:,None]
    # The dark lid ends in an ivory lower crescent and a thin tear track.
    crescent=g(q-1.401,.232)*smooth(-.241,-.894,u)
    sampled=mix(sampled,[231,222,202],.585*crescent*smooth(-3.68,-4.872,y))
    sampled=mix(sampled,[49,29,25],.766*blob(x-1.435-.22*(z+1.281),z+1.398,.104,.51)*smooth(-3.68,-4.872,y))
    sampled=mix(sampled,[181,144,109],.279*blob(x-3.787,z+2.345,2.219,1.035)*smooth(0,-4.625,y))
    sampled=mix(sampled,[76,72,66],.389*blob(x-3.715,z-3.586,1.49,1.11)*smooth(-.46,-3.58,y))
    granularity=smooth(1.077,2.001,q)*smooth(6.78,5.607,z)
    return sampled+((4.89*w+6.073*fine)*(.49+1.028*granularity))[:,None]

def eye_mesh(side):
    ns,nt=112,288
    rr,phi=np.meshgrid(np.linspace(.0001,1.033,ns),np.arange(nt)*2*PI/nt,indexing='ij')
    t,u=(rr*cos(phi)).ravel(),(rr*sin(phi)).ravel()
    x,z=lid_xy(t,u)
    q=rr.ravel()
    y=orbital_y(x,z,q)-.014
    v=xyz(side*x,y,z)
    f=closed_rows(ns+1,nt,side>0)
    photo=optics.color(v)
    dx=x-EX+.046+side*.016
    dz=z-.227
    a=np.arctan2(dz,dx)
    r=sqrt((dx/.995)**2+(dz/1.035)**2)
    # The pupil tapers to a point at its lower edge. Fit the shaded upper
    # arc below the top lid and a much paler crescent along the limbus.
    rp=(np.abs(dx/.298)**1.631+np.abs(dz/.49)**1.631)**(1/1.631)
    fibers=sin(a*134+1.63*r+sin(59*a)*1.5)*.4+sin(a*78+1.61*sin(a*22)+5.1*r)*.3+sin(211*a+1.11*sin(7*r))*.3
    specks=wave(r*11,sin(a)*9.554,cos(a)*11.301)
    pools=wave(r*3.6,sin(a)*4.34,cos(a)*2.84)
    iris=mix([53,99,112],[135,164,164],smooth(.312,.704,r+.065*fibers))
    iris=mix(iris,[166,185,187],g(r-.79,.125)*.674)
    iris=mix(iris,[86,126,142],.316*g(r-.647,.158)*sat(.497+pools))
    iris+=(fibers*18.32+specks*12.51+pools*10.36)[:,None]
    iris=mix(iris,[31,45,48],smooth(.723,.912,r+.016*fibers))
    iris=mix(iris,[155,173,178],smooth(.865,.986,r)*smooth(.34,-.79,u))
    iris=mix(iris,[22,34,37],smooth(1.163,.995,rp+.033*fibers))
    iris=mix(iris,[6,12,21],smooth(1.024,.953,rp))
    iris*=((1-.487*smooth(.284,1.02,u))*(1-.229*smooth(.877,1.021,q)))[:,None]
    iris=mix(iris,photo*col([.945,.955,.978]),.407+.196*smooth(.64,.996,q))
    iris=mix(iris,[58,76,81],.643*g(r-.919,.047)*smooth(.537,-.32,u))
    iris=mix(iris,[163,184,187],.694*g(r-.989,.057)*smooth(.51,-.324,u))
    iris+=(fibers*16.13+specks*10.294+pools*11.146)[:,None]
    iris=mix(iris,[6,14,23],.778*smooth(1.037,.856,rp))
    iris+=smooth(-.31,.881,u)[:,None]*col([3,7,14])
    iris*=1-.319*smooth(.536,1.029,u)[:,None]
    # Irregular skylight reflection sampled from the actual pupil highlight.
    iris+=blob(dx+.128*side,dz-.158,.045,.057)[:,None]*col([188,194,207])
    iris+=blob(dx+.193*side,dz-.096,.015,.029)[:,None]*col([103,116,118])
    back=v[-nt:].copy()
    back[:,1]=-4.139
    return np.vstack([v,back]),f,np.vstack([iris,iris[-nt:]])

def eyelid(side):
    phi,th=np.meshgrid(np.arange(204)*2*PI/204,np.arange(14)*2*PI/14,indexing='ij')
    t,u=cos(phi),sin(phi)
    r=.032-.012*u-.004*t
    scale=1.005+r*cos(th)
    x,z=lid_xy(t*scale,u*scale)
    y=orbital_y(x,z,np.ones_like(x))-.038-r*sin(th)
    c=mix([27,21,23],[61,36,39],smooth(-.42,-1,t)*smooth(.16,-.5,u)*.78)
    c=mix(c,[104,121,128],.751*g(u+.82,.448)*g(sin(th)-.946,.351))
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
    z=-2.294+(z+2.115)*1.152-.023*g(x,.172)*smooth(.317,.018,t)+.032*g(x,.526)*g(t,.263)
    z+=.047*blob(l-.632,t-.139,.236,.159)-.044*g(l,.319)*g(t-.177,.141)
    x*=.947
    y+=.011+.039*g(l,.065)+.036*sin(2*x)
    pos=xyz(x,y,z).reshape(-1,3)
    surface=optics.color(pos)*col([.944,.973,.995])
    c=mix(c.reshape(-1,3),surface,.568)
    contour=smooth(.693,.91,t)*.742+smooth(.873,.992,abs(sin(th)))*.402
    c=mix(c,[48,25,28],sat(contour).ravel())
    c+=wave(x*55.2,z*56.05,y*55.32).reshape(-1,1)*13.371
    return pos,closed_rows(n,m,True),c
