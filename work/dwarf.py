"""Continuous body-space deformation for the short-legged portrait (cm, Z up)."""

import numpy as np
from scipy.interpolate import PchipInterpolator


# Each column is the height of one anatomical section in the new stance.
# Keep toe boxes and pads full size. The greatest shortening occurs at the
# radius and tibia. The soft underside has its own curve between the limbs.
_Z = np.array([0, .52, 1.55, 2.38, 3.45, 5, 6, 7.5, 9.5, 11.5, 14, 17, 20, 43])
_FORE = PchipInterpolator(_Z, [
    0, .52, 1.53, 2.21, 2.75, 3.27, 3.58, 4.07, 4.93, 6.04, 7.86, 10.38, 13.35, 36.35,
])
_BELLY = PchipInterpolator(_Z, [
    0, .22, .62, .91, 1.28, 1.86, 2.36, 3.22, 4.59, 6.15, 8.44, 11.35, 14.35, 37.35,
])
_HIND = PchipInterpolator(_Z, [
    0, .52, 1.52, 2.18, 2.79, 3.43, 3.87, 4.61, 5.83, 7.23, 9.21, 12.08, 15.08, 38.08,
])


def _blend(lo, hi, t):
    a = np.clip((t - lo) / (hi - lo), 0, 1)
    return a * a * (3 - 2 * a)


def _deform(points):
    x, y, z = points.T
    fore = 1 - _blend(-10.1, -2.7, y)
    hind = _blend(4.4, 9.9, y)
    trunk = 1 - fore - hind
    height = fore * _FORE(z) + trunk * _BELLY(z) + hind * _HIND(z)

    # One continuous rising topline, including a rigid translation at the
    # head joint (26.25 -> 19.60) and at the base and tip of the raised tail.
    drop = 6.65 - 1.73 * _blend(-13.3, 12.6, y)
    guide_drop = 6.65 * fore + 5.65 * trunk + 4.92 * hind
    height += (guide_drop - drop) * _blend(7.5, 17, z)
    height += (z - drop - height) * _blend(15, 18, z)

    # Bring the short forearms under the bib while keeping one paw advanced.
    # Fold the hocks forward over the back paws instead of stretching the toes.
    side = np.tanh(.72 * x)
    foot = 1 - _blend(1.75, 8.5, z)
    joint = _blend(1.85, 7.3, z) * (1 - _blend(8.3, 15.9, z))
    lateral = _blend(1.5, 4.6, np.abs(x))
    wrist = _blend(3.65, 11.55, z) * (1 - _blend(11.55, 15.9, z))
    flex = joint + .5 * (1 + side) * (wrist - joint)
    reach = (.38 - .79 * side) * foot + (1.773 + .207 * side) * flex * lateral
    hock = (.13 - .27 * side) * foot - .67 * joint * lateral
    depth = y - fore * reach + hind * hock

    # Round the lower ribcage and shift the planted feet a little wider.
    ribs = _blend(-17, -8, y) * (1 - _blend(7, 16.5, y))
    barrel = _blend(3, 9.3, z) * (1 - _blend(14, 23.5, z))
    chest = fore * _blend(4.5, 11, z) * (1 - _blend(12, 18.5, z))
    width = x * (1 + .041 * ribs * barrel + .032 * chest)
    width += side * (.13 * foot + .10 * joint) * (fore + hind)
    return np.column_stack((width, depth, height))


def reshape(v):
    """Map rest-space vertices or arbitrary (..., 3) strand points."""
    points = np.asarray(v)
    flat = points.reshape(-1, 3)
    result = np.empty(flat.shape, dtype=np.result_type(points.dtype, np.float32))
    for start in range(0, len(flat), 131072):
        section = slice(start, start + 131072)
        result[section] = _deform(flat[section].astype(np.float64, copy=False))
    return result.reshape(points.shape)


def reshape_normals(v, n):
    """Transform normals at their original (undeformed) vertex or strand roots."""
    points = np.asarray(v).reshape(-1, 3)
    normals = np.asarray(n)
    flat = normals.reshape(-1, 3)
    if points.shape != flat.shape:
        raise ValueError("Each normal requires a corresponding rest-space position")
    result = np.empty(flat.shape, dtype=np.result_type(normals.dtype, np.float32))
    # Cross products of Jacobian columns form the cofactor matrix. Applying
    # that to a normal and renormalizing avoids a matrix inverse per vertex.
    offsets = np.eye(3) * .002
    for start in range(0, len(flat), 65536):
        section = slice(start, start + 65536)
        p = points[section].astype(np.float64, copy=False)
        dx, dy, dz = (_deform(p + d) - _deform(p - d) for d in offsets)
        nx, ny, nz = flat[section].T
        transformed = (np.cross(dy, dz) * nx[:, None] + np.cross(dz, dx) * ny[:, None]
                       + np.cross(dx, dy) * nz[:, None])
        length = np.linalg.norm(transformed, axis=1, keepdims=True)
        result[section] = transformed / np.maximum(length, 1e-20)
    return result.reshape(normals.shape)
