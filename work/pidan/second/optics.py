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
    3261: (18.52,.13,3.61,229.08,248.59,13.04),
    3270: (51.16,-10.10,6.63,266.35,262.17,12.63),
}
images={i:np.asarray(Image.open(base/'refs'/f'{i}.png').convert('RGB'),dtype='f') for i in cams}
matrix={i:Rotation.from_euler('zxy',cam[:3],degrees=True).as_matrix().astype('f') for i,cam in cams.items()}

def shape(p):
    x,y,z=np.moveaxis(p,-1,0)
    blend=np.exp(-((abs(x)-2.8)/2.03)**4-(z/2.56)**4-((y+5.6)/1.857)**4)
    return np.stack((x,y,z-.077*np.tanh(x)*blend),axis=-1)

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
