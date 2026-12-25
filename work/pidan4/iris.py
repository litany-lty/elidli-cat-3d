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
    a = side * x - 2.752
    dx = a + .031 - .052 * side
    dz = z - .182 - .012 * side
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
    stroma = 4.1 * clouds + 3.3 * flecks + 2.4 * pigment + 4.46 * fibers + 3.17 * shards

    # Slightly fuller than in the bright frame, with a gently pointed lower pole.
    pupil_x = (dx + .026 * dz) / (.341 + .051 * dz)
    pupil_z = dz / .522
    pupil = (abs(pupil_x) ** 1.74 + abs(pupil_z) ** 1.74) ** (1 / 1.74)
    pupil += .005 * flecks + .003 * pigment
    collar = _fade(.89, 1.63, pupil + .083 * fibers + .045 * flecks)
    color = _mix([68, 98, 106], [128, 154, 156], collar)
    color += stroma[:, None]

    # The pale crescent follows the lower cornea. Let both camera fits supply
    # its uneven brightness, gaps, and slight difference between the two eyes.
    ref = optics.color(p, 3255)
    alt = optics.color(p, 3261)
    photo = .77 * ref + .23 * alt
    edge = np.hypot((a + .053) / 1.016, (z - .19) / 1.057)
    edge += .007 * clouds + .004 * flecks
    lower = _fade(.18, -.52, dz)
    crescent = np.exp(-((edge - .839) / .063) ** 2) * lower
    color += crescent[:, None] * [34, 37, 40]
    color = _mix(color, [29, 40, 45], _fade(.825, .951, edge))
    color = _mix(color, photo * [.93, .935, .947], .24 + .28 * _fade(.56, .90, edge))
    color += (.37 * stroma * _fade(.99, .82, edge))[:, None]

    # A broad, interrupted band of reflected light along the wet lower rim.
    rim = np.exp(-((edge - 1.012) / .042) ** 2) * lower
    rim *= (.817 + .229 * t + .279 * clouds + .118 * flecks) * _fade(1.026, .952, q)
    color = _mix(color, [164, 182, 187], rim)
    color *= (1 - .55 * _fade(.19, .96, u))[:, None]
    color *= (1 - .31 * _fade(.871, 1.034, q))[:, None]

    # Preserve the actual window shape from the footage at low intensity.
    # The moving primary reflection comes from the renderer's corneal gloss.
    sky = _fade(-.13, .46, dz + .045 * clouds)
    dark = _mix([5, 11, 17], [17, 30, 43], sky)
    dark += (.23 * (np.minimum(ref, 53) - [12, 22, 30]))
    reflection = optics.color(p - [.046, .002, .034]) if side == 1 else ref
    dark += (.38 * np.maximum(reflection - 91, 0)) * _fade(.09, .234, dz)[:, None]
    catch = np.exp(-((dx+.087*side+.015*dz)/.055)**2-((dz-.094)/.069)**2)
    dark += catch[:, None]*[227, 229, 237]
    color = _mix(color, dark, _fade(1.063, .952, pupil))
    return np.clip(color, 2, 255).astype(np.float32)
