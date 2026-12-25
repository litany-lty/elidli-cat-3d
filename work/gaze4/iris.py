"""Pidan's corneal colour, in head-local centimetres and sRGB vertex units."""
import numpy as np
from scipy.ndimage import map_coordinates

import optics


def _fade(lo, hi, x):
    a = np.clip((x - lo) / (hi - lo), 0, 1)
    return a * a * (3 - 2 * a)


def _mix(a, b, amount):
    amount = amount[:, None]
    return np.asarray(a) * (1 - amount) + np.asarray(b) * amount


def iris(p, side, t, u, q):
    """Keep the gaze in head coordinates so changes to the lid reveal more iris."""
    x, _, z = p.T
    a = side * x - 2.773
    dx = a + .064 + .010 * side
    dz = z - .216 - .005 * side
    radius = np.hypot(dx, dz)
    rng = np.random.default_rng(4437 + int(side))

    def mottling(i, j):
        field = rng.standard_normal((96, 96), dtype=np.float32)
        return map_coordinates(field, (i, j), mode="grid-wrap", order=3)

    # Broken, slightly elongated flecks. Warp the grain with the local stroma
    # so no single line runs from the pupillary margin to the limbus.
    clouds = mottling(4.9 * dx, 4.9 * dz)
    flecks = mottling(17 * dx + .33 * clouds, 17 * dz - .27 * clouds)
    pigment = mottling(42 * dx, 42 * dz)
    angle = np.arctan2(dz, dx) * (96 / (2 * np.pi))
    fibers = mottling(angle + .37 * clouds + .12 * flecks, 6.6 * radius)
    shards = mottling(2 * angle - .58 * clouds, 9.8 * radius + .27 * flecks)
    stroma = 4.1 * clouds + 3.3 * flecks + 2.4 * pigment + 4.6 * fibers + 2.8 * shards

    # Slightly fuller than in the bright frame, with a gently pointed lower pole.
    pupil_x = (dx + .026 * dz) / (.346 + .025 * dz)
    pupil_z = dz / .512
    pupil = (abs(pupil_x) ** 1.77 + abs(pupil_z) ** 1.77) ** (1 / 1.77)
    pupil += .005 * flecks + .003 * pigment
    collar = _fade(.93, 1.73, pupil + .083 * fibers + .045 * flecks)
    color = _mix([58, 88, 97], [124, 147, 151], collar)
    color += stroma[:, None]

    # The pale crescent follows the lower cornea. Let both camera fits supply
    # its uneven brightness, gaps, and slight difference between the two eyes.
    ref = optics.color(p, 3255)
    alt = optics.color(p, 3261)
    photo = .77 * ref + .23 * alt
    edge = np.hypot((a + .028) / .998, (z - .218) / 1.012)
    edge += .007 * clouds + .004 * flecks
    lower = _fade(.18, -.52, dz)
    crescent = np.exp(-((edge - .806) / .084) ** 2) * lower
    color += crescent[:, None] * [29, 31, 32]
    color = _mix(color, [29, 40, 45], _fade(.827, .967, edge))
    color = _mix(color, photo * [.93, .935, .947], .24 + .28 * _fade(.56, .90, edge))
    color += (.37 * stroma * _fade(.99, .82, edge))[:, None]

    # A broad, interrupted band of reflected light along the wet lower rim.
    rim = np.exp(-((edge - .983) / .057) ** 2) * lower
    rim *= (.43 + .23 * t + .08 * clouds) * _fade(1.023, .92, q)
    color = _mix(color, [147, 166, 174], rim)
    color *= (1 - .55 * _fade(.19, .96, u))[:, None]
    color *= (1 - .42 * _fade(.865, 1.025, q))[:, None]

    # Preserve the actual window shape from the footage at low intensity.
    # The moving primary reflection comes from the renderer's corneal gloss.
    sky = _fade(-.13, .46, dz + .045 * clouds)
    dark = _mix([5, 11, 17], [17, 30, 43], sky)
    dark += (.23 * (np.minimum(ref, 53) - [12, 22, 30]))
    dark += (.46 * np.maximum(ref - 58, 0)) * _fade(.09, .234, dz)[:, None]
    color = _mix(color, dark, _fade(1.063, .952, pupil))
    return np.clip(color, 2, 255).astype(np.float32)
