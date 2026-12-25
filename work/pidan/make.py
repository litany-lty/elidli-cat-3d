import sys,time
from groom import *

out=BASE/(sys.argv[1] if len(sys.argv)>1 else 'test')
out.mkdir(exist_ok=True)
density=float(sys.argv[2]) if len(sys.argv)>2 else .28
step=float(sys.argv[3]) if len(sys.argv)>3 else 1.0
start=time.time()
def save(name,kind,v,f,c,head=False,extra=None,hairs=0):
    v=col(v)
    n=normals(v,f)
    d=dict(v=v,f=np.array(f,'i'),c=np.clip(col(c),2,255),n=n,kind=kind,head=head)
    if hairs and density>0:
        p,r,k,g_n=groom(kind,v,f,n,c,extra,int(density*hairs))
        d.update(h=col(p),r=col(r),k=col(np.clip(k,3,255)),gn=col(g_n))
    np.savez(out/(name+'.npz'),**d)
    print(name,len(v),len(d.get('h',[])),round(time.time()-start,2),flush=True)

def build():
    v,f=surface(skull_field,[(-8,8),(-8,7),(-6,7)],.080*step)
    save("01Face","head",v,f,face_color(v),True,hairs=205000)
    for s,side in ((1,'L'),(-1,'R')):
        v,f,c,a=pinna(s)
        save("02Ear."+side,"ear",v,f,c,True,a,24500)
        save("03Eye."+side,"eye",*eye_mesh(s),True)
        save("04Lid."+side,"lid",*eyelid(s),True)
    save("05Nose","nose",*nose_mesh(),True)
    curves=lines()
    for tag in ['lip','whisker']:
        save("06"+tag,tag,*whisker_tubes(curves,tag),True)
    if out.name in ('short','compact','draft'):
        return
    v,f,c,a=cat_tail()
    save("08Tail","tail",v,f,c,False,a,72700)
    v,f=surface(torso_field,[(-11,11),(-25,25),(-.6,31)],.165*step,3)
    save("07Body","body",v,f,torso_color(v),hairs=561000)
    make_pads()

def make_pads():
    verts,faces,colors=[],[],[]
    k=0
    for back in (True,False):
        for s in (-1,1):
            cx,cy=(4.94,14.245-s*1.09) if back else (4.485,-15.797-s*1.594)
            for off in [-1.566,-.538,.538,1.566,0.,-.56,.56]:
                pad=abs(off)<.59 and off not in [-.538,.538]
                lat=np.linspace(-PI*.5+.001,PI*.5-.001,16)[:,None]
                lon=np.arange(22)[None,:]*PI/11.
                dx=(.68 if pad else .412)*cos(lat)*cos(lon)+off
                dy=(.8 if pad else .536)*cos(lat)*sin(lon)+(.173+abs(off) if pad else -1.665+.232*off**2)
                a=.113 if back else .071
                pts=xyz(s*(cx+dx*cos(a)-dy*sin(a)),cy+dy*cos(a)+dx*sin(a),.212+.182*sin(lat))
                verts.append(pts.reshape(-1,3))
                faces.append(closed_rows(len(lat),22,s<0)+k)
                colors.append(np.tile([53,38,43],(pts.size//3,1)))
                k+=pts.size//3
    save('09Pads','pads',np.vstack(verts),np.vstack(faces),np.vstack(colors))

if __name__=='__main__':
    build()
