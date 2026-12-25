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
    flow=mix(flow,xyz(.317*xx,.363,-1.),smooth(-3.738,-4.924,z))
    cheek=blob(x-4.91,z+1.62,2.48,2.09)*smooth(1.1,-3.094,y)
    scatter=wave(1.83*xx,2.18*y,2.31*z)
    flow+=xyz(.116*scatter,.174*wave(y*1.83,z*1.87,xx*2.12),.179*scatter-.216*cheek)
    flow+=xyz(s*.17,.37,-.257)*cheek[:,None]
    ruff=smooth(-1.801,-4.542,z)*smooth(2.27,4.922,x)*face
    flow=mix(flow,xyz(s*(.711+.331*scatter),.726,-.754+.388*w+.194*scatter),ruff)
    hairlen=.626+.134*w+.057*scatter
    hairlen*=1-.531*face
    hairlen*=1-.353*muzzle
    hairlen*=1-.516*g(x,1.64)*face
    hairlen*=1-.834*smooth(1.444,1.087,q)*face
    hairlen+=.106*cheek+.328*blob(x-4.52,z+3.217,1.872,1.102)*smooth(1,-2,y)
    hairlen+=.456*blob(x-1.903,z+4.849,2.218,.824)*smooth(0,-4.793,y)
    hairlen+=.108*blob(x-.776,z+3.811,.903,.543)*smooth(-2,-6.252,y)
    # Short tipped coat on the cheekbone; a loose fringe on the lower jaw.
    hairlen*=1-.137*cheek-.123*face*smooth(.526,1.781,z)
    hairlen+=.21*ruff+.191*blob(x-2.133,z+4.976,1.657,.554)*smooth(1.1,-3.521,y)
    mask=(q>1.045)|(y>-3.434)
    mask&=(y>-6.52)|(abs(z+2.773)>.59)|(x>.882)
    mask&=(y>-6.21)|(abs(z+4)>.124)|(x>.288)
    lift=.628-.271*face+.106*w+.095*cheek+.087*scatter+.131*ruff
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
        variation=.491-.251*face+.187*face*smooth(.685,2.29,z)
        width=.00726-.00246*face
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
        tufts=smooth(.124,.4,t)*smooth(.879,.467,t)*inside*smooth(.234,.844,abs(u))
        flow=mix(flow,xyz(-np.sign(x)*(.933*u-.186),-.365,.277+.361*u+.082*wave(x,y,z)),inside)
        L=.164+.175*(1-t)+1.233*tufts*(.945+.24*wave(x*2.138,y*1.288,z*1.715))
        L+=.096*smooth(.9,1,t)
        lift=.383+.316*tufts
        mask=rand(count)>.78*inside*(1-tufts)
        C=mix(C,[236,226,231],(.203+.584*tufts)*inside)
        variation=.31
        width=.00628-.00191*inside
    # Local grooming waves keep neighbouring tufts coherent, with finer guard hairs.
    axis=unit(flow-n*dot(n,flow)[:,None])
    side=np.cross(n,axis)
    ripple=wave(x*1.735,y*1.554,z*1.94)
    fly=rand(count)>.969
    tilt=(.161+.154*fly)*gauss(count)+.162*ripple
    lift=np.clip(lift+.149*gauss(count)+.049*ripple+.124*fly,.12,1.08)
    L*=np.clip(1+.144*gauss(count)+.243*fly+.105*ripple,.526,1.754)
    sway=.093*gauss(count)+.069*wave(x*3.374,y*3.58,z*3.328)
    if kind in ('head','ear'):
        tilt+=.239*wave(4.01*x,2.93*y,4.39*z)+.113*gauss(count)
        sway+=.047*wave(3.2*y,3.4*z,4.2*x)
        L*=np.clip(.972+.127*gauss(count)+.288*fly,.639,1.613)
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
    if kind=='head':
        bright=.983+.786*(bright-.972)+.066*wave(x*4.16,y*3.276,z*3.97)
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
    if kind=='head':
        pepper=blob(abs(x)-4.737,z-.266,2.06,2.99)*smooth(1.728,-1.958,y)
        guard=smooth(.616,.882,hue*.262+dark*.548)*pepper
        tip=mix(tip,[43,38,33],.814*guard)
        band=mix(band,[66,52,44],.36*guard)
    colors=np.stack([base*.779,band,mix(band,tip,.924),tip],1)
    radius=width*np.clip(.996+.253*gauss(count)-.156*fly,.419,1.739)
    r=radius[:,None]*col([1,.94,.644,.054])[None,:]
    return pts[mask],r[mask],colors[mask],n[mask]

def lines():
    features=[]
    def line(pts,r,c,tag):
        features.append((pts,r,col(c),tag))
    u=np.linspace(0,1,29,dtype='f')
    # Follicle row, position, lateral reach, tip height, bow and depth.
    # The upper whiskers turn back towards the cheek, with the lower
    # whiskers hanging in loose, overlapping groups.
    shafts=[
        (0,2.27,6.83,1.12,-.36, 1.17),
        (0,2.01,5.97,.12,-.21,-.15),
        (0,1.31,4.46,-.61,.35,-.35),
        (0,1.69,5.97,-.94,.31,.34),
        (1,2.20,5.68,-1.82,.56,1.23),
        (1,2.39,6.72,-2.02,.32,1.49),
        (1,1.79,4.95,-2.55,.57,1.01),
        (1,1.16,3.17,-1.99,.28,-.89),
        (1,1.36,4.64,-3.54,.36,-.86),
        (2,2.28,5.62,-3.91,.72,.71),
        (2,1.78,4.88,-4.94,.67,.24),
        (2,1.42,3.27,-4.73,.46,-1.74),
        (2,1.18,2.92,-3.78,.41,-2.33),
        (3,2.03,3.36,-4.91,.59,-1.28),
        (3,1.78,2.69,-3.53,.39,-.73),
        (3,1.51,2.24,-4.27,.38,-1.73),
        (3,1.14,1.63,-3.31,.26,-2.23)
    ]
    rng=np.random.default_rng(49483)
    jitter=rng.uniform
    for side in [-1,1]:
        x=side*(.003+.941*u)
        z=-3.967-.255*abs(x)+.066*x*x
        y=muzzle_y(x,z)-.012
        line(xyz(x,y,z),(.019+.012*g(u,.184))*(1-u**1.31),[81,59,55],"lip")
        for index,(row,root,reach,height,bow,depth) in enumerate(shafts):
            xx=root+jitter(-.084,.084)
            zz=-3.029-.383*row+.045*(xx-1.46)-.091*(xx-1.57)**2+jitter(-.057,.057)
            yy=muzzle_y(np.array([xx]),np.array([zz]))[0]
            reach*=jitter(.866,1.021)-.023*side-.065*row
            height+=jitter(-.51,.464)-side*(.051+.049*row)-.369*row
            bow*=jitter(.77,1.343)
            bend=sin(PI*u)*(.307+.281*row)*jitter(.37,.873)
            px=side*(xx+reach*u+bend*.966)
            py=yy+.013+.653*depth*u-jitter(.634,1.214)*sin(PI*u)+jitter(-.317,.468)*u*u
            pz=zz+height*u+bow*sin(PI*u)+jitter(-.056,.053)*sin(2*PI*u)
            radius=jitter(.00646,.00903)*np.maximum(.022,(1-u)**.756)
            pigment=[231,226,215] if index not in (2,7,14) else [97,82,70]
            line(xyz(px,py,pz),radius,pigment,"whisker")
        for i in range(5):
            x0=2.93+.356*i+jitter(.025,.159)
            z0=1.79+jitter(.12,.66)
            y0=muzzle_y(np.array([x0]),np.array([z0]))[0]
            dx=(1.12+.652*i+jitter(.03,1.26))*u
            dz=(3.04-.427*i+jitter(-.369,.763))*u-1.017*u*u
            pos=xyz(side*(x0+dx),y0-1.886*u+.972*u*u,z0+dz)
            line(pos,jitter(.00385,.00665)*(1-u**1.27),[212,198,176] if i%3 else [98,72,49],"whisker")
    z=-3.292-.676*u
    x=.011*sin(PI*u)
    y=muzzle_y(x,z)-.004
    line(xyz(x,y,z),.017+.004*g(u-1,.41),[76,48,50],"lip")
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
