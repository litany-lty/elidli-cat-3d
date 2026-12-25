from pathlib import Path
import sys
import numpy as np
import cv2

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent))
from dwarf import reshape, reshape_normals
from cat import HEAD


def scene():
    points, colors, normals = [], [], []
    for file in sorted((out.parent / 'coat').glob('*.npz')):
        part = np.load(file)
        v, n, c = part['v'], part['n'], part['c']
        if file.stem[:2] in ['06']:
            continue
        if 'h' in part and file.stem[:2] in ['07', '08']:
            v = np.concatenate((v, part['h'][:, 2]))
            n = np.concatenate((n, part['gn']))
            c = np.concatenate((c, part['k'][:, 2]))
        if part['head']:
            p, m = v @ HEAD.T + np.array([1.19, -20.18, 19.6]), n @ HEAD.T
        else:
            p, m = reshape(v), reshape_normals(v, n)
        points.append(p)
        normals.append(m)
        colors.append(c)
    return np.vstack(points), np.vstack(normals), np.vstack(colors)


def preview(v, n, c, angle, elev, name, width, height, magnification):
    phi, alpha = np.deg2rad([angle, elev])
    back = np.array([np.sin(phi)*np.cos(alpha), -np.cos(phi)*np.cos(alpha), np.sin(alpha)])
    right = np.array([np.cos(phi), np.sin(phi), 0])
    up = np.cross(back, right)
    center = [0, -2, 15.8]
    u, w, z = ((v - center) @ np.stack((right, up, back), axis=1)).T
    px = np.rint(width*.50 + u*magnification).astype(int)
    py = np.rint(height*.50 - w*magnification).astype(int)
    valid = (px>=0)&(px<width)&(py>=0)&(py<height)
    order = np.argsort(z)
    idx = order[valid[order]]
    canvas = np.zeros((height, width, 3),np.float32)
    zbuf = np.zeros((height, width),np.float32)
    light = np.array([.15, -.65, .73])
    diffuse = .71 + .32 * np.maximum(0, n@light) + .12 * np.maximum(0, n@back)
    canvas[py[idx], px[idx]] = np.asarray(c[idx], np.float32)*diffuse[idx,None]
    zbuf[py[idx], px[idx]] = z[idx] + 64
    kernel = np.ones((5,5),np.uint8)
    missing = zbuf==0
    canvas[missing] = cv2.dilate(canvas,kernel)[missing]
    zbuf = cv2.dilate(zbuf, kernel)
    shade = cv2.GaussianBlur(zbuf, (21,21), 5)
    canvas *= np.clip(1 - .09*np.maximum(0,shade-zbuf),.55,1)[...,None]
    canvas[zbuf==0] = [243,241,239]
    canvas = cv2.GaussianBlur(canvas, (3,3), .72)
    cv2.imwrite(str(out / (name + '.png')),np.clip(canvas[:,:,::-1],0,255).astype(np.uint8))


v, n, c = scene()
preview(v,n,c,88,2,'side',1020,700,17)
preview(v,n,c,44,10,'threequarter',1020,810,17)
preview(v,n,c,1,4,'front',740,780,18)
