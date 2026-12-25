import shutil
from pathlib import Path
from cat import *

# Short fine hairs bridge the lip, alar folds, and the edge of the nose leather.
def nose_hairs(count):
    gen=np.random.default_rng(66787)
    uniform=gen.random
    noise=gen.standard_normal
    xx=gen.uniform(-1.459,1.459,count).astype('f')
    x=abs(xx)
    z=gen.uniform(-4.312,-2.069,count).astype('f')
    t=(-z-2.207)/1.159
    cutoff=np.interp(t,[0,.12,.265,.423,.6,.857,1.02],[.25,.743,.746,.588,.384,.169,.006])*1.203
    fac=smooth(1.398,.799,x)*smooth(-2.066,-2.484,z)*smooth(-4.317,-3.629,z)
    core=(t>.074)&(t<1.02)&(x<cutoff)&(x>.012)
    mask=(uniform(count)<fac)&(~core)&((x>.081)|(z>-3.29))
    xx,z=xx[mask],z[mask]
    x,s=abs(xx),np.sign(xx)
    y=muzzle_y(xx,z)
    count=len(xx)
    root=xyz(xx,y,z)
    ux=skull_field(xx+.01,y,z)-skull_field(xx-.01,y,z)
    uy=skull_field(xx,y+.01,z)-skull_field(xx,y-.01,z)
    uz=skull_field(xx,y,z+.01)-skull_field(xx,y,z-.01)
    normal=unit(xyz(ux,uy,uz))
    slope=smooth(-2.549,-3.26,z)
    sweep=unit(xyz(.25*xx+.87*s*slope+.16*noise(count),-.29+.079*noise(count),.93-1.397*slope+.195*noise(count)))
    sweep=unit(sweep-normal*dot(sweep,normal)[:,None])
    L=(.175+.042*slope)*np.clip(1+.24*noise(count),.416,1.441)
    radius=np.clip(.00452+.00091*noise(count),.0029,.0066)
    radii=radius[:,None]*col([1,.892,.596,.063])
    positions=[]
    for u in [0,.33,.71,1]:
        positions.append(root+(L[:,None]*(sweep*(u*.856)+normal*(-.05+.666*u-.256*u*u))))
    pigment=face_color(root)
    pigment=mix(pigment,[227,213,192],.147*smooth(-2.748,-3.411,z))
    pigment=mix(pigment,[59,42,40],.537*g(x,.136)*smooth(-3.198,-3.837,z))
    pigment*=np.clip(.972+.134*noise(count),.58,1.38)[:,None]
    colors=pigment[:,None,:]*np.array([.707,.962,1.044,1.053])[None,:,None]
    return dict(h=np.stack(positions,axis=1),k=colors,r=radii,gn=normal)

def eyelash_hairs(count):
    gen=np.random.default_rng(83160)
    noise=gen.standard_normal
    side=gen.choice([-1,1],count)
    phi=gen.uniform(.047,PI-.071,count)
    q=gen.uniform(1.017,1.214,count)
    x,z=lid_xy(q*cos(phi),q*sin(phi))
    y=muzzle_y(x,z)
    p=xyz(side*x,y,z)
    n=unit(xyz(side*(.13+.43*cos(phi)),-1,.35*sin(phi)))
    flow=unit(xyz(side*(.594+.32*cos(phi)+.21*noise(count)),-.32+.12*noise(count),-.74+.28*noise(count)))
    L=np.clip(.093+.038*noise(count),.031,.186)
    radius=np.clip(.0045+.0008*noise(count),.0027,.0063)
    r=radius[:,None]*col([.973,.842,.596,.028])
    pos=[]
    for u in [0,.33,.71,1]:
        pos.append(p+L[:,None]*(flow*u+n*(.73*u-.237*u*u-.046)))
    color=mix([41,29,24],[131,103,72],smooth(1.048,1.23,q)*.843)
    color*=np.clip(.996+.249*noise(count),.36,1.68)[:,None]
    return dict(h=np.stack(pos,axis=1),k=np.repeat(color[:,None,:],4,axis=1),r=r,gn=n)

import sys
for directory in sys.argv[1:]:
    folder=BASE/directory
    path=folder/'01Face.npz'
    d=dict(np.load(path))
    patches=[nose_hairs(32714 if directory=='short' else 7762),eyelash_hairs(2798 if directory=='short' else 993)]
    for more in patches:
        for key in more:
            d[key]=np.concatenate((d[key],col(more[key])))
    print(directory,len(d['h']), 'face hairs')
    d['k']=np.clip(d['k'],2,255)
    np.savez(path,**d)
    for item in folder.glob('0[1-6]*.npz'):
        attrs=dict(np.load(item))
        scale=optics.scale
        attrs['v']=optics.shape(attrs['v'])*scale
        attrs['n']=normals(attrs['v'],attrs['f'])
        if 'h' in attrs:
            attrs['h']=optics.shape(attrs['h'])*scale
            attrs['gn']=unit(attrs['gn']/scale)
        if str(attrs['kind']) in ('whisker','lip'):
            width=5 if str(attrs['kind'])=='whisker' else 10
            v=attrs['v'].reshape(-1,29,width,3)
            v[:,-1]+=unit(v[:,-2]-v[:,-2].mean(1,keepdims=True))*.000242
            if directory=='compact' and width==5:
                center=v.mean(2,keepdims=True)
                v[:]=center+1.411*(v-center)
        np.savez(item,**attrs)
