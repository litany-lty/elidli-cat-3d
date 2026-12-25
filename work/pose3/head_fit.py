"""Fit sparse symmetric landmarks to three same-shot frames, in cm."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "short"
names = ("eye", "ear", "nose", "nasal_point", "lip", "chin", "inner", "outer", "canthus", "earrim")
# Named positions in the v2 head's coordinate system. Positive X is left on the cat.
start = np.array([[2.92,-5.91,-.1], [7.63,-1.3,8.12], [0,-7.75,-3.21],[0,-7.46,-3.86],
                  [0,-7.35,-4.34], [0,-6.17,-5.79], [1.74,-5.71,-.51], [4.11,-5.18,.15],
                  [2.02,-5.6,.84],[7.05,-1.21,3.74]])
sigma = np.array([[0,0,0], [.48,1.3,.9], [0,.65,.34], [0,.65,.34], [0,.8,.42], [0,.96,.58],
                  [.18,.24,.28], [.24,.24,.28], [.16,.24,.28],[.5,.67,.55]])
obs = np.array([
    [[193,269],[276.5,271],[118,132],[344,142],[236,315],[234,325],[234,333],[232,352],
     [213,285],[257,287],[174,255],[293,259],[204,257],[266,260],[130,216],[321,215]],
    [[216,249.5],[294,255.5],[141,118],[343,141],[262,292],[258,302],[256,312],[248,340],
     [236,264],[278,268],[198,234],[309,243],[229,239],[283,245],[140,205],[326,207]],
    [[305,253],[348.5,270],[254,119],[355,185],[342,299],[339,307],[336,316],[314,342],
     [318,270],[345,284],[290,240],[354,257],[315,240],[346,260],[214,205],[0,0]]], float)
weights = np.array([1.3,1.3,3.8,3.8,1.8,2,2.8,5.2,2.1,2.1,2,2,3.,3.,5.,5.])
init_cam = np.array([[5,3,1,223,266,13],[21,2,2,225,253,12.8],[53,4,5,238,259,12.8]])
landmark = np.flatnonzero(sigma)

def expand(coords):
    pts=[]
    for x,y,z in coords:
        if x:
            pts.append([-x,y,z])
        pts.append([x,y,z])
    return np.array(pts)

def project(pts,cam,lens):
    yaw,pitch,roll,x,y,scale = cam
    v=Rotation.from_euler('zxy',[yaw,pitch,roll],degrees=True).apply(pts)
    depth=1+v[:,1]*scale/lens
    return np.column_stack((x+v[:,0]*scale/depth,y-v[:,2]*scale/depth))

def parameters(flat):
    pts = start.copy()
    pts.flat[landmark] = flat[18:]
    return pts,flat[:18].reshape(3,6)

def residual(flat,lens,prior):
    pts,cams = parameters(flat)
    pixels = np.array([project(expand(pts),c,lens) for c in cams])
    delta = (pixels-obs) / weights[:,None]
    delta[obs==0]=0
    regularizer=(flat[18:]-start.ravel()[landmark])/sigma.ravel()[landmark]
    similarity = np.diff(cams[:,5])/.48
    local_coherence=np.diff((pts-start)[2:5,1])/.165
    return np.r_[delta.ravel(),regularizer*prior,similarity,local_coherence]

def fit(lens,prior):
    initial = np.r_[init_cam.ravel(),start.ravel()[landmark]]
    result=least_squares(residual,initial,args=(lens,prior))
    xyz,cams=parameters(result.x)
    print('lens',lens,'prior',prior,round(result.cost,1))
    print('cameras',cams.round(2))
    for name,v,dd in zip(names,xyz,xyz-start):
        print(name,v.round(2),'change',dd.round(2))
    for i,c in enumerate(cams):
        v=project(expand(xyz),c,lens)
        print(i,'diff',np.round(v-obs[i],1).T)
    return xyz,cams

if __name__=="__main__":
    for lens in (590,815,1150):
        fit(lens,1)
