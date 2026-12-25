"""Camera fits for three views of Pidan, with local units in cm."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import map_coordinates
from PIL import Image

base=Path(__file__).resolve().parents[1]
scale=np.array([1.047,1.02,1.032],dtype='f')
cams={
    3255: (8.07,10.33,2.72,223.45,253.09,13.25),
    3259: (13.002,1.074,1.929,220.35,250.193,13.3463),
    3261: (18.52,.13,3.61,229.08,248.59,13.04),
    3270: (51.16,-10.10,6.63,266.35,262.17,12.63),
}
images={i:np.asarray(Image.open(base/('pidan4' if i==3259 else 'refs')/f'{i}.png').convert('RGB'),dtype='f') for i in cams}
matrix={i:Rotation.from_euler('zxy',cam[:3],degrees=True).as_matrix().astype('f') for i,cam in cams.items()}

def shape(p):
    # Brow, nose, jaw and whiskers share the same small pose adjustment.
    x,y,z=np.moveaxis(p,-1,0)
    side=np.tanh(.95*x)
    socket=np.exp(-((abs(x)-2.8)/1.76)**4-(z/2.47)**4-((y+5.6)/1.857)**4)
    pad=np.exp(-((abs(x)-1.62)/1.29)**2-((z+3.46)/.927)**2-((y+6.9)/1.54)**2)
    cheek=np.exp(-((abs(x)-5.5)/1.68)**2-((z+1.986)/1.96)**2-((y+2.08)/3.6)**2)
    muzzle=np.exp(-(x/1.38)**2-((z+3.186)/.981)**2-((y+7.16)/1.159)**2)
    outer_eye=np.exp(-((abs(x)-3.404)/.691)**2-((z-.394)/.989)**2-((y+5.469)/.981)**2)
    chin=np.exp(-(x/1.936)**2-((z+5.188)/.87)**2-((y+6.361)/1.144)**2)
    xx=x-.039*cheek-.048*muzzle-.172*side*cheek
    yy=y+.046*side*pad-.074*cheek-.138*chin
    zz=z-(.071+side*(.03+.011*z))*socket+.042*side*outer_eye+.073*side*pad+.114*cheek*side-.04*muzzle
    return np.stack((xx,yy,zz),axis=-1)

def screen(p,i=3255):
    cam=cams[i]
    x,y,z=(shape(p)*scale @ matrix[i].T).T
    k=cam[5]/(1+y*cam[5]/815)
    return cam[3]+k*x,cam[4]-k*z

def aligned(p):
    x,y=screen(p)
    x,y=x-234.769328,y-268.889692
    k,h=.51529148,.02701041
    return 250+(k*x+h*y)/(k*k+h*h),287+(k*y-h*x)/(k*k+h*h)

def color(p,i=3255):
    u,v=screen(p,i)
    return np.stack([map_coordinates(images[i][:,:,ch],[v,u],order=1,mode='nearest')
                     for ch in range(3)],axis=-1)
