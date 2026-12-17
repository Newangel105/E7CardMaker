"""Recover scene-colored passages through a portrait without cutting its silhouette.

Called after combining both masks, before interpolating colors behind the effects.
Use the scene RGB estimated from the source image, before fitting the kit palette.
"""
import numpy as np
from PIL import Image, ImageFilter


def _dilate(m, r=1):
    return np.asarray(Image.fromarray(m.astype(np.uint8)).filter(ImageFilter.MaxFilter(2*r + 1))) > 0


def _reach(seeds, region):
    """Four-connected growth cannot jump a dark strand, even diagonally."""
    a = seeds & region
    for _ in range(max(a.shape)):
        b = a.copy()
        b[1:] |= a[:-1]
        b[:-1] |= a[1:]
        b[:, 1:] |= a[:, :-1]
        b[:, :-1] |= a[:, 1:]
        b &= region
        if np.array_equal(a, b):
            break
        a = b
    return a


def refine_mask(px, M, E, P, scene, *, glare=False):
    """Return a float32 foreground mask. Inputs are RGB and probabilities in [0, 1].

    A gap can contain a small island of sky accepted by both models and also a
    stretch that both called face or neck. Grow only from the accepted sky. A
    similarly colored but disconnected costume, face or eye stays untouched.
    Set glare=True to include pale sky above a backlit silhouette.
    """
    out = np.clip(np.array(M, np.float32, copy=True), 0, 1)
    if P is None or scene is None or not out.size:
        return out
    from character import _lab
    c = _lab(np.asarray(scene, np.float32))
    # Neutral/dark surroundings are easily confused with skin, hair and line art.
    if np.hypot(*c[1:]) < 18 or c[0] < 30:
        return out
    d = np.linalg.norm(_lab(np.asarray(px, np.float32)) - c, axis=2)
    same = (d < 14) & (E < .25)
    seeds = same & (out < .2) & (P[0] > .7)
    # The scene color must already be characteristic of the known background.
    # This vetoes a dominant hair or outfit color that happens to match the sky.
    if seeds.sum() < max(.005 * out.size, .72 * same.sum()):
        return out
    protected = _dilate(P[3] + P[4] > .05, 2)
    # Require 3x3 support for a seed. Eye and mouth halos are barriers.
    reached = _reach(~_dilate(~seeds), same & ~protected)
    if glare:
        # Pale sky lies near the line segment from the scene color to white.
        # White clothing and skin need a stricter veto than saturated sky.
        ray = 1 - np.asarray(scene, np.float32)
        residual = 1 - np.asarray(px, np.float32)
        u = (residual @ ray) / max(np.dot(ray, ray), 1e-6)
        dist = np.linalg.norm(residual - u[..., None] * ray, axis=2)
        haze = (u < 1.06) & (dist < np.minimum(.074, .14 * u + .018))
        haze &= (E < .25) & ~protected & (P[2] + P[5:8].sum(axis=0) < .15)
        # Require existing evidence of glare before touching any pale area.
        light = haze & (out < .15) & (u < .60)
        if light.sum() > .02 * out.size:
            seed = ~_dilate(~light) | reached
            hit = _reach(seed, reached | haze)
            if np.count_nonzero(hit & ~reached & (out > .5)) < .015 * out.size:
                out[hit] = 0
    # One soft pixel at the boundary, with no propagation through that fringe.
    fringe = _dilate(reached) & (d < 25) & (E < .25) & ~protected
    out[fringe] = np.minimum(out[fringe], np.clip((d[fringe] - 14) / 11, 0, 1))
    return out
