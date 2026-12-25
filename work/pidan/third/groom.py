from anatomy import *

rng=np.random.default_rng(4895)

def rand(n):
    return rng.random(n,dtype='f')

def gauss(n):
    return rng.standard_normal(n,dtype='f')

def samples(v,f,n,count):
    a,b,c=v[f].transpose(1,0,2)
    area=length(np.cross(b-a,c-a)).astype('d')
    idx=f[np.searchsorted(np.cumsum(area),rng.random(count)*area.sum())]
    a,b=sqrt(rand(count)),rand(count)
    weights=xyz(1-a,a*(1-b),a*b)
    def sample(data):
        return (data[idx]*weights[:,:,None]).sum(1)
    return sample(v),unit(sample(n)),sample

def head_groom(p,n):
    xx,y,z=p.T
    x,s=abs(xx),np.sign(xx)
    t,u,q=eye_polar(x,z)
    face=smooth(.1,-4.36,y)
    w=wave(x,y,z)
    dn=smooth(3.56,-.674,z)
    side=smooth(.8,4.039,x)
    flow=xyz(s*(.17+.75*side)*(.85+.15*w),.76,-.42+smooth(-1.24,4.54,z)*.766)
    flow=mix(flow,xyz(s*(.36+side*.92),.346,.909-1.14*dn*side),face)
    flow=mix(flow,xyz(s*(.39+t*.14),.18,.46*u+.095),smooth(2.39,1.242,q)*face)
    muzzle=smooth(-1.902,-3.04,z)*smooth(3.99,2.53,x)*face
    flow=mix(flow,xyz(s,.342,-.216),muzzle)
    flow=mix(flow,xyz(.315*xx,.19,.97),g(x,.98)*face*smooth(-2.66,-1.68,z))
    flow=mix(flow,xyz(.225*xx,.52,-1.),smooth(-3.738,-4.924,z))
    hairlen=.674+.143*w
    hairlen*=1-.531*face
    hairlen*=1-.353*muzzle
    hairlen*=1-.516*g(x,1.64)*face
    hairlen*=1-.834*smooth(1.444,1.087,q)*face
    hairlen+=.175*blob(x-4.529,z+2.44,1.626,1.413)*smooth(1,-2,y)
    hairlen+=.274*blob(x-1.872,z+4.93,2.472,.749)*smooth(0,-4.793,y)
    hairlen+=.108*blob(x-.776,z+3.811,.903,.543)*smooth(-2,-6.252,y)
    mask=(q>1.067)|(y>-3.434)
    mask&=(y>-6.545)|(abs(z+2.768)>.602)|(x>.793)
    mask&=(y>-6.21)|(abs(z+4)>.124)|(x>.288)
    lift=.68-.274*face+.081*w
    return flow,hairlen,lift,mask

def body_groom(p,n):
    x,y,z=p.T
    s=np.sign(x)
    wave1=wave(x*.637,y*.788,z*.681)
    wave2=wave(x,y*.77,z*.592)
    legs=smooth(15.87,6.62,z)*smooth(5.873,11.816,abs(y))
    side=smooth(1,9,abs(x))
    flow=xyz(.247*s*side+.154*wave1,1,-.911*side+.212*wave2)
    jaw=smooth(-11.89,-18.31,y)*smooth(11.786,17.027,z)
    flow=mix(flow,xyz(.64*s*side,.612,-1),jaw)
    flow=mix(flow,xyz(.172*s,.126+wave2*.154,-1),legs)
    flow=mix(flow,xyz(.126*s,-1,-.412),smooth(3.73,1.014,z))
    hairlen=1.079+.129*wave1+.041*wave2
    hairlen+=.348*g(y-1,10.32)*smooth(12.87,6,z)
    hairlen*=(1-.465*legs)*(.342+.658*smooth(.02,4,z))
    return flow,hairlen,.539+.086*wave2-.146*legs,z>.178

def groom(kind,v,f,n,c,extra,count):
    p,n,sample=samples(v,f,n,count)
    x,y,z=p.T
    C=sample(c)
    if kind=='head':
        flow,L,lift,mask=head_groom(p,n)
        face=smooth(-.535,-5.726,y)
        variation=.462-.251*face+.158*face*smooth(.685,2.29,z)
        width=.0083-.00282*face
    if kind=='body':
        flow,L,lift,mask=body_groom(p,n)
        variation=.643-.225*smooth(13,7,z)
        width=.0097-.0022*smooth(11,2,z)
    if kind=='tail':
        attr=sample(extra)
        t,flow=attr[:,0],attr[:,1:]
        L=(1.509+.24*wave(x,y,z))*(1-.484*smooth(.347,1.013,t))
        lift=.665+.133*wave(y,z,x)
        mask=np.ones(count,bool)
        variation=.57-.17*smooth(.723,.97,t)
        width=np.full(count,.0101,'f')
    if kind=='ear':
        t,u,ant=sample(extra).T
        flow=xyz(.552*np.sign(x),.117,1)
        inside=smooth(.31,.76,ant)
        tufts=smooth(.124,.4,t)*smooth(.879,.467,t)*inside*smooth(.133,.75,abs(u))
        flow=mix(flow,xyz(-np.sign(x)*(.933*u-.186),-.389,.264+.243*u),inside)
        L=.185+.191*(1-t)+1.166*tufts
        L+=.096*smooth(.9,1,t)
        lift=.383+.316*tufts
        mask=rand(count)>.62*inside*(1-tufts)
        C=mix(C,[227,221,231],.424*inside)
        variation=.31
        width=.00712-.0021*inside
    # Local grooming waves keep neighbouring tufts coherent, with finer guard hairs.
    axis=unit(flow-n*dot(n,flow)[:,None])
    side=np.cross(n,axis)
    ripple=wave(x*1.735,y*1.554,z*1.94)
    fly=rand(count)>.969
    tilt=(.161+.154*fly)*gauss(count)+.162*ripple
    lift=np.clip(lift+.149*gauss(count)+.049*ripple+.124*fly,.12,1.08)
    L*=np.clip(1+.144*gauss(count)+.243*fly+.105*ripple,.526,1.754)
    sway=.093*gauss(count)+.069*wave(x*3.374,y*3.58,z*3.328)
    along=unit(axis+side*tilt[:,None])
    offsets=[]
    for u in [0,.332,.72,1]:
        curve=along*(u*(.74+.19*u))+side*(sway*sin(PI*u))[:,None]
        curve+=n*((1.45*u-.58*u*u)*lift-.035)[:,None]
        pos=p+curve*L[:,None]
        if kind=='body':
            pos[:,2]=np.maximum(pos[:,2],.041)
        offsets.append(pos)
    pts=np.stack(offsets,axis=1)
    # Golden agouti shafts, with broken dark tips and a few pale guard hairs.
    b=smooth(235,107,C[:,0])*.74+.26
    b*=smooth(28,71,C[:,0])*.846+.154
    strength=b*variation
    if kind=='head':
        strength*=1-.692*face*smooth(3.958,2.717,abs(x))*smooth(-2.776,-3.17,z)
    tone=gauss(count)
    hue=gauss(count)
    bright=np.clip(.964+.199*tone+.667*strength*hue,.303,1.814)
    base=C*bright[:,None]+strength[:,None]*xyz(7.,4.,0.)
    band=mix(base,[240,223,197],strength*rand(count)*.84)
    dark=rand(count)
    tip=mix(base,[22,19,19],np.minimum(.96,strength*1.715*smooth(.217,.697,dark)))
    tip=mix(tip,[237,222,204],strength*smooth(.861,1,rand(count))*.98)
    if kind=='head':
        wool=face*smooth(.514,1.978,z)*smooth(5.782,4.116,z)
        tick=smooth(.507,.913,dark)*wool
        tip=mix(tip,[32,29,27],tick*.81)
        band=mix(band,[66,57,55],tick*.47)
    colors=np.stack([base*.779,band,mix(band,tip,.924),tip],1)
    radius=width*np.clip(.996+.253*gauss(count)-.156*fly,.419,1.739)
    r=radius[:,None]*col([1,.94,.644,.054])[None,:]
    return pts[mask],r[mask],colors[mask],n[mask]

def lines():
    # Fine, tapering vibrissae, the lower lip and the short groove below the nose.
    features=[]
    def line(pts,r,c,tag):
        features.append((pts,r,col(c),tag))
    u=np.linspace(0,1,29,dtype='f')
    for s in [-1,1]:
        x=s*(.025+1.157*u)
        z=-3.988-.082*sin(u*PI*.718)-.102*u
        y=muzzle_y(x,z)-.023
        line(xyz(x,y,z),(.031+.031*g(u,.198))*(1-u**1.23),[74,56,55],"lip")
        for j in range(4):
            for i in range([5,6,6,5][j]):
                xx=.984+.318*i+rand(1)[0]*.191
                zz=-2.938-.442*j+.043*(xx-1.52)-.071*(xx-1.52)**2-.074*rand(1)[0]
                yy=muzzle_y(np.array([xx]),np.array([zz]))[0]
                span=(4.685+.846*i+1.154*rand(1)[0])*(.871+.121*sin(j*.896))
                vx=.762+.188*rand(1)[0]
                vy=-.158+.108*i-.482*rand(1)[0]
                vz=-.117-.234*j+.276*rand(1)[0]
                drop=(.18+.139*rand(1)[0])*u*u
                p=xyz(s*(xx+span*vx*u),yy-.035+span*(vy*u-.269*sin(PI*u)),zz+span*(vz*u-drop))
                radius=(.0051+rand(1)[0]*.0027)*np.maximum(.024,(1-u)**.758)
                color=[240,232,211] if rand(1)[0]>.137 else [69,52,44]
                line(p,radius,color,"whisker")
        for i in range(8):
            x0=2.974+.236*i+.178*rand(1)[0]
            z0=2.059+rand(1)[0]*.464
            y0=muzzle_y(np.array([x0]),np.array([z0]))[0]
            dx=(1.213+.421*i+1.46*rand(1)[0])*u
            dz=(3.619-.239*i+1.228*rand(1)[0])*u-1.09*u*u
            pos=xyz(s*(x0+dx),y0-1.916*u+.75*u*u,z0+dz)
            line(pos,(.009-.005*rand(1)[0])*(1-u**1.23),[213,194,168] if i%4 else [90,61,40],"whisker")
    z=-3.302-.729*u
    x=np.zeros_like(u)
    y=muzzle_y(x,z)-.012
    line(xyz(x,y,z),.028+.019*g(u-1,.35),[65,48,51],"lip")
    return features

def whisker_tubes(features,tag):
    verts,faces,colors=[],[],[]
    count=0
    for pts,r,c,name in features:
        if tag!=name:
            continue
        tang=unit(np.gradient(pts,axis=0))
        perp=unit(np.cross(tang, col([0,1,0])))
        bitan=unit(np.cross(tang,perp))
        sides=10 if tag=='lip' else 5
        t=np.arange(sides)*2*PI/sides
        disp=perp[:,None,:]*cos(t)[None,:,None]+bitan[:,None,:]*sin(t)[None,:,None]
        strand=(pts[:,None,:]+r[:,None,None]*disp).reshape(-1,3)
        verts.extend(strand)
        faces.extend(closed_rows(len(pts),sides)+count)
        colors.extend(np.broadcast_to(c,strand.shape))
        count+=len(strand)
    return col(verts),np.asarray(faces,'i'),col(colors)
