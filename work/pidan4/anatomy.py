from cat import *

def pinna(side):
    # Sweep a folded ear from the low lateral root to the rolled tip.
    # The opposing surfaces share the same hollow and have positive thickness.
    knots=[0,.16,.3,.5,.65,.8,.91,.97,1.]
    shape=[
        [3.21,5.81,-1.79,-.85,1.56,.52,.08],
        [2.97,6.59,-2.35,-.52,2.81,1.19,.35],
        [2.67,6.76,-2.961,-1.24,3.898,1.26,.803],
        [2.82,7.029,-3.637,-2.025,5.356,.896,.92],
        [4.162,7.311,-3.683,-2.262,6.514,.604,.639],
        [5.615,7.701,-3.538,-2.487,7.418,.417,.399],
        [6.588,7.709,-3.357,-2.681,8.001,.317,.18],
        [6.998,7.587,-3.288,-2.896,8.271,.193,.084],
        [7.275,7.298,-3.113,-3.099,8.335,.018,.0],
    ]
    if side>0:
        shape=[
            [3.174,5.772,-1.73,-.433,1.504,.541,.082],
            [2.94,6.623,-2.31,-.287,2.806,1.174,.381],
            [2.709,6.754,-3.008,-.46,3.844,1.252,.752],
            [3.154,6.689,-3.897,-.927,5.233,.892,.926],
            [4.05,6.808,-3.961,-1.32,6.372,.617,.666],
            [5.577,7.143,-3.629,-1.917,7.392,.393,.397],
            [6.821,7.462,-3.281,-2.294,7.981,.239,.145],
            [7.344,7.648,-2.979,-2.518,8.275,.14,.058],
            [7.607,7.633,-2.761,-2.733,8.409,.017,.0],
        ]
    n,m=98,156
    t,theta=np.meshgrid(np.linspace(0,1,n),np.arange(m)*2*PI/m,indexing='ij')
    inner,outer,iy,oy,z,thick,cup=PchipInterpolator(knots,shape)(t).transpose(2,0,1)
    u=sin(theta)
    anterior=cos(theta)
    a=inner+(outer-inner)*(.5+.5*u)
    ridge=smooth(.08,.653,anterior)*g(abs(u)-.833,.154)
    y=iy+(oy-iy)*(.5+.5*u)+cup*(anterior**2-.338*ridge)-thick*anterior*.55
    # Fold the anterior lip around the concha, with a hollow and tragus.
    basin=smooth(.337,.759,anterior)*smooth(.084,.292,t)*smooth(.888,.574,t)
    hollow=blob(u-.087,t-.427,.618,.194)
    border=g(u-.776,.193)*smooth(.079,.353,anterior)*smooth(.285,.45,t)*smooth(.927,.694,t)
    y+=.345*basin*hollow-.253*border
    a-=.168*border
    # A low, shallow pocket at the basal outer margin.
    y-=.312*blob(u-.716,t-.366,.274,.091)*smooth(.028,.47,anterior)
    a+=.081*blob(u-.878,t-.331,.21,.083)
    roll=g(u+.886,.127)*smooth(.296,.51,t)*smooth(.983,.837,t)
    y-=.112*roll
    a+=.061*roll
    if side<0:
        a-=.098*g(t-.61,.227)
        z-=.162*smooth(.11,.916,t)
        y+=.124*g(t-.611,.241)*u
        y+=.388*g(t-.487,.259)*smooth(-.19,-.916,u)
        y-=.282*g(t-.697,.228)*smooth(.14,.991,u)
        a+=.151*g(t-.722,.163)*u
        a+=.052*smooth(.944,1,t)
        a+=.127*g(t-.749,.139)*smooth(.35,.877,u)
        z+=.107*smooth(.954,1,t)
    else:
        a+=.034*g(t-.969,.106)
        z-=.117*smooth(.21,.89,t)
        y+=.138*g(t-.817,.249)*u-.104*smooth(.416,.842,t)
    z+=.093*g(t-.547,.184)*u*side
    v=xyz(side*a,y,z).reshape(-1,3)
    f=closed_rows(n,m,side<0)
    pink=smooth(.387,.811,anterior)*smooth(.215,.435,t)*smooth(.986,.811,t)
    color=mix([94,77,63],[129,99,76],smooth(.1,.61,t))
    color=mix(color,[95,61,41],g(u+.935,.193))
    color=mix(color,[51,37,32],smooth(.51,.968,t)*smooth(.54,.978,np.abs(u)))
    color=mix(color,[145,119,93],smooth(.13,.601,anterior)*.713)
    inner=mix([61,38,37],[199,151,132],smooth(.284,.786,t))
    inner=mix(inner,[225,203,183],g(u+.42,.28)*.23)
    color=mix(color,inner,pink)
    color=mix(color,[42,29,27],smooth(.852,.972,t)*.913)
    color=mix(color,[42,33,29],.901*g(u+.938,.128)*smooth(.353,.774,t))
    color+=wave(a*2,y*2,z*2)[:,:,None]*6.2
    pigment=optics.color(v)*col([1.019,1.012,.997])
    blend=smooth(-.334,.371,anterior)*smooth(.042,.31,t)*smooth(.956,.68,t)
    color=mix(color.reshape(-1,3),pigment,.852*blend.ravel())
    concha=blend*smooth(.202,.42,t)*smooth(.97,.79,t)
    color=mix(color,[206,187,196],.306*concha.ravel())
    color=mix(color,[103,67,82],.886*(basin*hollow).ravel())
    color=mix(color,[221,192,192],.762*border.ravel())
    color=mix(color,[46,34,33],.697*smooth(.878,.952,t).ravel()*smooth(.706,.954,abs(u)).ravel())
    return v,f,color,xyz(t,u,anterior).reshape(-1,3)

def torso_field(sx,y,z):
    x=np.abs(sx)
    # Broad, short-coupled ribcage with a soft abdominal pouch.
    d=ell(x,y,z,(0,-3.32,16.8),(8.195,14.45,8.673),2)
    def join(c,r,k,tilt=0):
        nonlocal d
        d=smin(d,ell(x,y,z,c,r,tilt),k)
    join((0,7.456,16.36),(8.74,11.88,8.985),2.665,4)
    join((0,14.235,16.2),(8.31,8.495,9.433),2.36,-4)
    join((0,4.41,11.69),(7.142,11.025,5.568),2.62,1)
    join((0,-10.33,17.84),(7.012,9.041,8.01),1.837,-3)
    join((0,-14.47,19.29),(6.521,6.221,7.142),1.86,-21)
    join((0,-16.31,22.57),(5.907,5.933,6.742),1.45,-18)
    join((0,-16.9,21.18),(6.593,5.785,4.118),.64,-16)
    join((0,-13.84,14.831),(5.249,4.94,4.56),1.62,3)
    # One forepaw is forward. The extensor group recedes into the wrist.
    s=np.sign(sx)
    wy=y-.061*(z-12) + s*(1.594*smooth(15,2,z))
    arm=ell(x,wy,z,(4.994,-11.5,16.17),(3.033,5.18,7.35),12)
    arm=smin(arm,ell(x,wy,z,(4.688,-12.12,11.419),(2.48,3.035,5.04),-4),1.17)
    arm=smin(arm,ell(x,wy,z,(4.493,-12.936,7.01),(2.046,2.175,5.431),-10),1.09)
    arm=smin(arm,ell(x,wy,z,(4.405,-13.623,3.785),(1.647,1.732,3.001),-3),.92)
    d=smin(d,arm,1.084)
    # Folded stifle, hock, metatarsus and rear haunch.
    by=y+s*1.09*smooth(15,3,z)
    rear=ell(x,by,z,(5.068,14.23,15.18),(4.046,7.205,9.005),-12)
    rear=smin(rear,ell(x,by,z,(5.36,11.875,11.68),(3.269,4.694,4.624),-27),1.35)
    rear=smin(rear,ell(x,by,z,(5.19,15.626,9.857),(2.335,2.778,5.046),48),1.32)
    rear=smin(rear,ell(x,by,z,(4.943,16.178,4.676),(1.729,1.773,4.55),-24),.84)
    d=smin(d,rear,1.133)
    for back in (False,True):
        px,py=paw_coords(sx,y,back)
        foot=ell(px,py,z,(0,.151,1.556),(2.067,2.56,1.529),6)
        foot=smin(foot,ell(px,py,z,(0,.87,2.08),(1.832,2.021,1.897),19),.733)
        for off in [-1.566,-.538,.538,1.566]:
            toe=ell(px,py,z,(off,-1.711+.237*off**2,1.106),(.633,1.364,1.052),3)
            foot=smin(foot,toe,.15)
        d=smin(d,foot,.639)
    # A natural contact plane and shallow wrinkles in the scruff.
    d=-smin(-d,z-.103,.172)
    phase=y+.317*(z-23)+.068*x**2+.172*sin(1.18*x)
    d+=smooth(18.2,24.1,z)*g(y+10.6,3.1)*(.099*sin(5.45*phase)+.147*sin(2.96*phase))
    return d

def paw_coords(x,y,back):
    s=np.sign(x)
    X,Y=(4.94,14.245-s*1.09) if back else (4.485,-15.797-s*1.594)
    # Outward rotation of each paw, with a slight natural stagger.
    px=np.abs(x)-X
    py=y-Y
    tilt=.113 if back else .071
    return px*cos(tilt)+py*sin(tilt),py*cos(tilt)-px*sin(tilt)

def torso_color(p):
    x,y,z=p.T
    ax=abs(x)
    w=wave(x*.63,y*.42,z*.77)
    micro=wave(x*2.3,y*2.6,z*2.7)
    zz=z+.49*w+.088*micro
    base=mix([170,124,79],[87,81,75],smooth(7.15,18.7,zz))
    base=mix(base,[58,56,54],smooth(15.82,23.91,zz))
    base=mix(base,[130,100,72],.33*g(x,4.32)*smooth(18.7,25.4,z))
    base=mix(base,[39,37,37],.56*g(x,1.669)*smooth(17.9,24.9,zz)*(.39+.61*g(y+9.4,9.12)))
    dors=g(y+13.38,5.73)
    base=mix(base,[56,48,43],.53*smooth(16.34,21.773,zz)*dors)
    # Cinnamon patch immediately to the cat's right of the tail base, visible at 88–89 s.
    spot=blob(x+4.533+.224*w,y-15.16+.25*micro,1.404,2.153)*smooth(20.5,23.144,z)
    base=mix(base,[164,109,64],smooth(.092,.996,spot))
    base=mix(base,[80,57,42],g(spot-.12,.102)*.31*smooth(.016,.089,spot))
    # Warm shaded bib and two soft folds between chest and chin.
    neck=smooth(-14.77,-20.987,y+.41*w)*smooth(10,17,z)
    base=mix(base,[186,142,91],neck)
    chest=smooth(-14.36,-17.87,y)*g(x,4.58)*smooth(7.5,14,z)
    base=mix(base,[229,198,156],chest*.97)
    crease=g(z-19.541-.077*x*x-.194*w,.34)*neck
    base=mix(base,[74,51,33],crease*.676)
    base=mix(base,[101,68,43],.445*neck*g(z-17.772-.043*x*x-.14*w,.32))
    base=mix(base,[241,222,194],neck*g(x,3.72)*smooth(20.558,22.036,z))
    # Ventral ochre field and scattered tabby dashes.
    amber=smooth(15.53,8.86,zz)*g(y-.4,11.87)
    base=mix(base,[209,163,109],amber*.978)
    base=mix(base,[234,199,152],g(x,4.58)*smooth(14,6,zz))
    sidemarks=g(cos(.94*y+.19*ax+.361*w),.254)*g(ax-4.165,2.236)*smooth(10.901,5.391,z)
    base=mix(base,[104,66,36],sidemarks*(.444+.222*w))
    # Faint, broken bands on the insides of the legs and dark toe clefts.
    for back in (False,True):
        px,py=paw_coords(x,y,back)
        zone=(smooth(6.36,11.427,y) if back else smooth(-5.3,-11.04,y))*smooth(18.07,7.8,zz)
        leg=mix([145,122,94],[100,91,79],smooth(2.75,10.254,zz))
        inner=smooth(5.664,2.626,ax)
        leg=mix(leg,[204,167,118],inner*.653)
        band=sin(2.195*z+.55*py+.15*px+.312*w+.1*micro)
        leg=mix(leg,[50,39,32],smooth(.567,1,band)*(.234+.59*inner)*smooth(1.171,5,z))
        pen=smooth(2.84,.83,z)*smooth(-.45,-1.56,py)
        leg=mix(leg,[192,163,126],.77*pen)
        leg=mix(leg,[32,27,25],smooth(.419,.043,abs(sin(px*PI/1.06)))*pen)
        leg=mix(leg,[54,45,39],smooth(.862,.232,z+.122*w))
        base=mix(base,leg,zone)
    return base+(10.5*w+5.5*micro)[:,None]

# A raised tail with a soft double bend and a dark, rounded tip.
TAIL_KNOTS=col([[0,19.537,20.11],[.26,21.272,23.48],[-.55,22.132,27.111],
                [-1.2,22.461,30.332],[-.773,23.008,33.421],[1.532,23.562,35.408],
                [5.074,23.652,35.996],[8.788,22.94,35.148],[12.365,21.248,34.336],
                [15.692,19.18,35.472],[17.451,18.31,38.478]])
def cat_tail():
    n,m=234,96
    u=np.r_[0.,np.cumsum(length(np.diff(TAIL_KNOTS,axis=0)))]
    u/=u[-1]
    spline=CubicSpline(u,TAIL_KNOTS,axis=0)
    t,phi=np.meshgrid(np.linspace(0,1,n,dtype='f'),np.arange(m)*2*PI/m,indexing='ij')
    center=spline(t)
    tangent=unit(spline(t,1))
    axis=unit(np.cross(tangent,col([.235,1.,.41])))
    other=unit(np.cross(tangent,axis))
    radial=cos(phi)[...,None]*axis+sin(phi)[...,None]*other
    r=PchipInterpolator([0,.13,.4,.685,.931,.967,.986,.997,1],
        [2.405,2.27,2.07,1.914,1.799,1.596,1.124,.555,.024])(t)
    pos=center+r[...,None]*radial
    ww=wave(*pos.transpose(2,0,1))
    b=sin(51*t+.56*ww+.36*cos(phi))
    light=sat(.44-.426*radial[:,:,2]+.35*radial[:,:,1])
    c=mix([91,80,69],[204,168,123],smooth(.75,.343,t)*light)
    c=mix(c,[54,47,43],smooth(.16,.967,b)*(.36+light*.365))
    c=mix(c,[92,89,88],smooth(.52,.78,t)*.624)
    c=mix(c,[36,34,37],smooth(.727,.845,t+.024*ww))
    c+=ww[:,:,None]*8.158
    return pos.reshape(-1,3),closed_rows(n,m),c.reshape(-1,3),np.c_[t.ravel(),tangent.reshape(-1,3)]
