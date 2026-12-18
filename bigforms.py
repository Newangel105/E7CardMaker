"""M3 painter, phase B: big forms built from the flat cel-shaded target (PLAN.md, M3).

Human-style construction, back to front: back hair, skin, clothing, face, front hair, accessories. Every body
part is a few LARGE kit shapes. Each base shape is a dark outline twin with the fill on top (slightly
smaller), so contours such as the jaw and the chin come from ONE big form: the face is one balloon pair
whose point is the chin (user's notes, 17 Dec 2026). Off-palette colours are an opaque base plus an
identical-geometry tint (co-registered pair). The background is one flat square in the scene colour.

Input is flatten.flatten_layers' result (tone map, tone colours, the part of each tone): every part is
painted in its base tone first, its other main colour areas (gold collar on a navy uniform) over it.

Fitting (no RGB error): each shape maximises a per-pixel gain map with the kit's own differentiable
renderer (joint.c, one layer): +1 on its part's pixels that do not show the right colour yet, a cheap
penalty on parts painted later (they cover the spill), a heavy one on the background and on parts already
painted correctly. The face adds an edge term: a band just inside the jaw/chin line where the face meets
neck, clothing or background is rewarded, the band just outside is penalised, so the balloon's point and
sides land on the chin and the jaw instead of a circle that skips the chin tip. Finally refine() moves all
shapes together through joint.Stack against the flat image (colours and opacities frozen, outline twins
and tints tied to their fill) so the dark rims sit on the drawn contours.

    from bigforms import build_from_flat
    layers, info = build_from_flat(flat_result)          # flat_result = flatten.flatten_layers(im, P)

    python bigforms.py [cases ...]    -> see evaluate.py for the measured run over the 15 portraits
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

APP = Path('D:/Test/E7Studio')
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))
from common import KIT, card, render  # noqa: E402,F401  (the kit modules as the app loads them)
import joint  # noqa: E402
from flatten import rgb2lab  # noqa: E402

BG, HAIR, FACE, EYES, MOUTH, SKIN, CLOTH, ACC, FX = range(9)
PART_NAMES = ('background', 'hair', 'face', 'eyes', 'mouth', 'skin', 'clothing', 'accessory', 'effects')
FACESET = (FACE, EYES, MOUTH)
PAL = np.array([list(bytes.fromhex(c[1:])) for c in card.PALETTE], np.float32)
PAL_LAB = rgb2lab(PAL / 255)
BLACK = card.PALETTE.index('#000000')
_ALPHA = np.round(np.arange(.15, .91, .05), 2)
_MIX = PAL[:, None, None] * (1 - _ALPHA[None, None, :, None]) + PAL[None, :, None] * _ALPHA[None, None, :, None]
_MIX_LAB = rgb2lab(_MIX / 255)

# Back to front: (step, parts, mass shapes, mass kinds, strand shapes, secondary colour areas, min Lab distance
# of a secondary area from the base colour). Masses are fitted from region moments; strands (hair) start on
# the tips of the region's free edge (strand_inits). 'front' is the hair again: every hair pixel that a later
# part (skin, clothing, face) covered, i.e. the bangs and the locks over face, neck and shoulders.
BODY = ('circle', 'roundedSquare', 'balloon', 'pill', 'halfCircle', 'triangle')
LOCKS = ('balloon', 'triangle', 'moonEdge')
STEPS = (('hair', (HAIR,), 2, ('circle', 'balloon', 'roundedSquare', 'pill', 'halfCircle'), 9, 0, 24.),
         ('skin', (SKIN,), 2, BODY, 0, 0, 0.),
         ('clothing', (CLOTH,), 3, BODY + ('square',), 0, 3, 12.),
         ('face', FACESET, 1, ('balloon',), 0, 0, 0.),
         ('front', (HAIR,), 0, (), 9, 0, 24.),
         ('accessory', (ACC,), 3, BODY + ('square',), 0, 2, 12.))
STRAND_DEV = math.radians(40)   # a strand points away from the crown within this angle
STRAND_ASPECT = {'balloon': 2.2, 'triangle': 1.8}
CRESCENTS = 10           # hair strand crescents (shade and shine locks), RECIPES.md: ~13 strands per human card
CRESCENT_KINDS = ('moonCurve', 'moonEdge', 'triangle')
CRESCENT_DE = 10.        # a hair tone this far (Lab) from the hair base colour gets crescents
CRESCENT_SLACK = 8.      # black/white + tint may be this much worse (Lab) than the best palette mix   # height / width of a strand at least
FACE_ASPECT = 1.2        # face balloon width / height at most (visible width .77w <= .92 h)
FACE_DEV = math.radians(50)   # face balloon point within this angle of straight down
DARK_FILL = 50.          # fill luminance (0-255) below which a shape gets no outline twin
FRONT_KEEP = 3.          # front strands lie on the face, where the eye looks first: pruned last
FACE_HAIR_LOW = -1.5     # ... below the eye line (side hair beside the cheeks is hard to repaint)
MAX_LAYERS = 61          # PLAN 4b (revised): background 1 + forms <= 60; the weakest shapes are pruned above it

# Gain of a pixel for a shape of the current step (see module doc).
TODO, LATER, LATER_HAIR, DONE, WRONG, SCENE, EFFECT = 1., -.25, -.4, -2.5, -.3, -3., -.15
FACE_HAIR = -.75         # the face balloon spilling into hair: the front step must repaint it
SEC_SAME = -1.5          # a secondary colour area spilling onto its own part's base colour
JAW_IN, JAW_OUT, JAW_R = 3., -4., 2   # face edge band: reward inside, penalty outside, width (work px)
LR = np.array([1., 1., .035, .035, .035])  # Adam step: x, y (work px), log w, log h, angle (rad)
LINE = 1.6               # outline rim per side, card px (378 wide)
TWIN_OPACITY = .85


# --------------------------------------------------------------------------------------------- colours

_ALLOWED = None   # bool mask over card.PALETTE for the current build (None = all colours)


def colour_layers(rgb, slack=4.):
    """[(palette index, opacity)]: the nearest palette colour, or an opaque base plus a co-registered tint when
    that is clearly closer (Lab). Returns (layers, Lab error)."""
    lab = rgb2lab(np.asarray(rgb, np.float32)[None] / 255)[0]
    d1 = np.linalg.norm(PAL_LAB - lab, axis=1)
    d2 = np.linalg.norm(_MIX_LAB - lab, axis=-1)
    if _ALLOWED is not None:     # E7_GREY: black, white and grey only
        d1[~_ALLOWED] = np.inf
        d2[~_ALLOWED] = np.inf
        d2[:, ~_ALLOWED] = np.inf
    j = int(d1.argmin())
    a, b, k = np.unravel_index(int(d2.argmin()), d2.shape)
    if a != b and d2[a, b, k] + slack < d1[j]:
        return [(int(a), 1.), (int(b), float(_ALPHA[k]))], float(d2[a, b, k])
    return [(j, 1.)], float(d1[j])


WHITE = card.PALETTE.index('#ffffff')
_TINT_K = np.flatnonzero((_ALPHA >= .3 - 1e-6) & (_ALPHA <= .45 + 1e-6))


def crescent_colour(rgb):
    """Colour of a hair strand crescent the human way (gallery RECIPES.md sec. 5): an opaque black or white base
    plus a same-shape tint of the hair hue at opacity .3-.45, unless that is clearly worse than colour_layers."""
    lab = rgb2lab(np.asarray(rgb, np.float32)[None] / 255)[0]
    best = None
    for a in (BLACK, WHITE):
        d = np.linalg.norm(_MIX_LAB[a][:, _TINT_K] - lab, axis=-1)
        if _ALLOWED is not None:
            d[~_ALLOWED] = np.inf
        b, k = np.unravel_index(int(d.argmin()), d.shape)
        if b != a and (best is None or d[b, k] < best[0]):
            best = (float(d[b, k]), [(int(a), 1.), (int(b), float(_ALPHA[_TINT_K[k]]))])
    cols, err = colour_layers(rgb)
    if best is None or best[0] > err + CRESCENT_SLACK:
        return cols, err
    return best[1], best[0]


# --------------------------------------------------------------------------------------------- masks

def dilate(m, r):
    if r <= 0:
        return m.copy()
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * r + 1))) > 0


def box(a, r):
    """Mean over a (2r+1)^2 window, edges clamped."""
    p = np.pad(a.astype(np.float32), r, mode='edge').cumsum(0).cumsum(1)
    p = np.pad(p, ((1, 0), (1, 0)))
    k = 2 * r + 1
    return (p[k:, k:] - p[:-k, k:] - p[k:, :-k] + p[:-k, :-k]) / (k * k)


def main_piece(m):
    """The connected piece of m around its most solid point (geodesic dilation, 4-neighbour)."""
    seed = np.unravel_index(np.argmax(box(m, 3) * m), m.shape)
    piece = np.zeros_like(m)
    piece[seed] = True
    n = 1
    while True:
        g = piece.copy()
        g[1:] |= piece[:-1]; g[:-1] |= piece[1:]; g[:, 1:] |= piece[:, :-1]; g[:, :-1] |= piece[:, 1:]
        g &= m
        k = int(g.sum())
        if k == n:
            return piece
        piece, n = g, k


def moments(m):
    """Centre, semi-axes (major, minor) and major-axis angle of a region."""
    ys, xs = np.nonzero(m)
    cx, cy = xs.mean() + .5, ys.mean() + .5
    cov = np.cov(np.stack([xs, ys])) + np.eye(2) * .25
    ev, evec = np.linalg.eigh(cov)
    return cx, cy, 2 * math.sqrt(ev[1]), 2 * math.sqrt(ev[0]), math.atan2(evec[1, 1], evec[0, 1])


# --------------------------------------------------------------------------------------------- one shape

def point_dir(kind, th):
    """Angle of the direction a shape points to (balloon point, triangle apex), or None."""
    if kind == 'balloon':
        return th + math.pi / 2
    if kind == 'triangle':
        return th - math.pi / 2
    return None


def clamp_axis(kind, p, axis):
    """Keeps a strand pointing away from the crown: its point within +-dev of the radial direction."""
    crown, dev = axis
    if crown is None:   # the face balloon: point down within +-dev, not wider than FACE_ASPECT x its height
        p[2] = min(p[2], p[3] + math.log(FACE_ASPECT))
        a = (p[4] + math.pi) % (2 * math.pi) - math.pi
        p[4] = min(max(a, -dev), dev)
        return p
    phi = point_dir(kind, p[4])
    if phi is None:
        return p
    # a strand is long: its height at least STRAND_ASPECT times its width
    p[2] = min(p[2], p[3] - math.log(STRAND_ASPECT[kind]))
    r = math.atan2(p[1] - crown[1], p[0] - crown[0])
    d = (phi - r + math.pi) % (2 * math.pi) - math.pi
    if abs(d) > dev:
        p[4] += math.copysign(dev, d) - d
    return p


class Gain:
    """Fits single kit shapes to a per-pixel gain map with joint.c: score = sum(gain * coverage)."""

    def __init__(self, gain):
        self.H, self.W = gain.shape
        g = np.ascontiguousarray(gain, np.float32)
        self.k = g / joint.GROUND_S[0]
        self.gsum = float(g.sum())
        self.G = np.zeros((self.H, self.W, 3), np.float32)
        self.G[..., 0] = -self.k   # d(score)/d(canvas) for a black layer: canvas = ground * (1 - coverage)

    def stack(self, kind, p):
        s = joint.Stack([dict(type=kind, x=.5, y=.5, width=.5, height=.5, rotation=0., color='#000000', opacity=1.)],
                        self.W, self.H)
        s.p[0, :5] = p
        s.clamp()
        return s

    def score(self, C):
        return self.gsum - float((self.k * C[..., 0]).sum())

    def run(self, kind, p, steps, lr=LR, axis=None):
        if axis is not None:
            p = clamp_axis(kind, np.array(p, np.float64), axis)
        s = self.stack(kind, p)
        m = np.zeros(5); v = np.zeros(5)
        best = (-np.inf, s.p[0, :5].copy())
        for t in range(1, steps + 1):
            C = s.forward()
            S = self.score(C)
            if S > best[0]:
                best = (S, s.p[0, :5].copy())
            g = s.backward(self.G.copy())[0, :5]   # joint.c overwrites its G argument in place
            m = .8 * m + .2 * g; v = .95 * v + .05 * g * g
            mh = m / (1 - .8 ** t); vh = v / (1 - .95 ** t)
            decay = .55 + .45 * math.cos(math.pi * (t - 1) / steps)
            s.p[0, :5] += lr * decay * mh / (np.sqrt(vh) + 1e-12)
            if axis is not None:
                clamp_axis(kind, s.p[0], axis)
            s.clamp()
        S = self.score(s.forward())
        if S > best[0]:
            best = (S, s.p[0, :5].copy())
        return best


def coverage(kind, p, W, H):
    s = joint.Stack([dict(type=kind, x=.5, y=.5, width=.5, height=.5, rotation=0., color='#000000', opacity=1.)], W, H)
    s.p[0, :5] = p
    s.clamp()
    return 1 - s.forward()[..., 0] / joint.GROUND_S[0]


def inits(kind, m):
    """Start parameters of one kind for region m: the shape's long axis along the region's major axis, both
    directions for shapes with a point or a flat side. Shape axes: u = (cos a, sin a), v = (-sin a, cos a)."""
    cx, cy, a, b, ang = moments(m)
    L, S = 2.1 * a, 2.1 * b
    out = []

    def add(w, h, th):
        out.append(np.array([cx, cy, math.log(max(w, 3.)), math.log(max(h, 3.)), th]))
    vert = (ang - math.pi / 2, ang + math.pi / 2)  # v axis along the major axis
    horiz = (ang, ang + math.pi)                    # u axis along the major axis
    if kind == 'circle':
        add(S, L, vert[0])
    elif kind in ('square', 'roundedSquare'):
        add(.9 * S, .9 * L, vert[0])
    elif kind == 'balloon':
        for t in vert:
            add(S / .77, L, t)
    elif kind == 'triangle':
        for t in vert:
            add(1.6 * S, L, t)
    elif kind == 'moonEdge':
        for t in vert:
            add(S / .35, L, t)
    elif kind == 'pill':
        add(L, S / .38, horiz[0])
    elif kind == 'halfCircle':
        for t in horiz:
            add(L, 2 * S, t)
    elif kind == 'moonCurve':
        for t in horiz:
            add(L, S / .19, t)
    return out


def face_inits(m):
    """Balloon starts for the face: point (the chin) downwards within +-45 degrees, centre a little above the
    visible face (the forehead is under the bangs)."""
    cx, cy, a, b, ang = moments(m)
    ys, xs = np.nonzero(m)
    width = float(np.percentile(xs, 97) - np.percentile(xs, 3)) + 1
    height = float(np.percentile(ys, 98) - np.percentile(ys, 2)) + 1
    out = []
    for deg in (-40, -25, -12, 0, 12, 25, 40):
        th = math.radians(deg)
        h = 1.25 * height
        tip = np.array([-math.sin(th), math.cos(th)])
        c = np.array([cx, cy]) - tip * .12 * h
        out.append(('balloon', np.array([c[0], c[1], math.log(max(width / .8, 4)), math.log(max(h, 4)), th])))
    return out


def strand_inits(m, crown, free, kinds=('balloon', 'triangle'), most=8):
    """Starts for hair strands: tips are the local maxima of the distance from the crown along the region's
    free edge (where hair meets face, skin, clothing or background). Each tip gives a balloon with its point
    on the tip (and a triangle with its apex there), axis from the crown through the tip, length from the
    tip to the inner side of the hair at that angle, width from the neighbouring tips."""
    ys, xs = np.nonzero(m)
    if len(ys) < 12:
        return []
    cx, cy = crown
    dx, dy = xs + .5 - cx, ys + .5 - cy
    r = np.hypot(dx, dy)
    phi = np.arctan2(dy, dx)
    nb = int(round(2 * math.pi / math.radians(3)))
    b = ((phi + math.pi) / (2 * math.pi) * nb).astype(np.int64) % nb
    rmax = np.full(nb, -1.); rmin = np.full(nb, np.inf); arg = np.full(nb, -1, np.int64)
    for i in np.argsort(r):
        rmin[b[i]] = min(rmin[b[i]], r[i])
    order = np.argsort(-r)
    seen = np.zeros(nb, bool)
    for i in order:
        if not seen[b[i]]:
            seen[b[i]] = True; rmax[b[i]] = r[i]; arg[b[i]] = i
    on_free = np.array([a >= 0 and free[ys[a], xs[a]] for a in arg])
    tips = []
    for k in range(nb):
        if rmax[k] < 0 or not on_free[k]:
            continue
        nbh = [rmax[(k + j) % nb] for j in (-3, -2, -1, 1, 2, 3)]
        if rmax[k] >= max(nbh) and rmax[k] - min(nbh) >= 1.5:
            tips.append(k)
    out = []
    tips.sort(key=lambda k: -(rmax[k] - rmin[k]))
    for k in tips[:most]:
        i = arg[k]
        tx, ty = xs[i] + .5, ys[i] + .5
        ang = phi[i]
        d = np.array([math.cos(ang), math.sin(ang)])
        L = max(4., rmax[k] - rmin[k])
        # width: angular extent of the bins around the tip that stay near its length
        span = 1
        while span < 12 and rmax[(k + span) % nb] > rmax[k] - .5 * L and rmax[(k - span) % nb] > rmax[k] - .5 * L:
            span += 1
        wid = max(3., 2 * span * math.radians(3) * max(rmax[k] - .5 * L, 2.))
        th = math.atan2(-d[0], d[1])   # the shape's v axis along d: balloon point on the tip
        for kind in kinds:
            if kind == 'balloon':
                h = L / .97
                c = np.array([tx, ty]) - d * .49 * h
                out.append((kind, np.array([c[0], c[1], math.log(wid / .77), math.log(h), th])))
            elif kind == 'triangle':
                h = L / .87
                c = np.array([tx, ty]) - d * .43 * h
                out.append((kind, np.array([c[0], c[1], math.log(1.3 * wid), math.log(h), th + math.pi])))
    return out


_RNG = np.random.default_rng(7)


def best_shape(gain, m, kinds, extra=(), short=16, long=40, top=2, keep=5, jitter=10, whole=None, axis=None):
    """Best (score, kind, params). Every start (moment starts of the region m and of the whole target
    `whole`, plus `extra`) and `jitter` random variations of it are scored with one forward pass; short
    Adam runs from the best `keep`, long runs from the best `top`."""
    G = Gain(gain)
    starts = [(k, p) for k in kinds for p in inits(k, m)] + list(extra)
    if whole is not None and whole.sum() > 1.3 * m.sum():
        starts += [(k, p) for k in kinds for p in inits(k, whole)]
    pool = []
    for k, p in starts:
        size = math.exp(.5 * (p[2] + p[3]))
        for j in range(jitter + 1):
            q = p.copy()
            if j:
                q[:2] += _RNG.standard_normal(2) * .12 * size
                q[2:4] += _RNG.standard_normal(2) * .22
                q[4] += _RNG.standard_normal() * .25
            if axis is not None:
                q = clamp_axis(k, q, axis)
            pool.append((G.score(G.stack(k, q).forward()), k, q))
    pool.sort(key=lambda r: -r[0])
    res, seen = [], []
    for S, k, q in pool:
        if any(k == k2 and np.abs(q[:2] - q2[:2]).max() < 2 and np.abs(q[2:] - q2[2:]).max() < .08 for k2, q2 in seen):
            continue
        seen.append((k, q))
        res.append(G.run(k, q, short, axis=axis) + (k,))
        if len(seen) >= keep:
            break
    res.sort(key=lambda r: -r[0])
    best = None
    for S, q, k in res[:top]:
        S2, q2 = G.run(k, q, long, LR * .6, axis=axis)
        if best is None or S2 > best[0]:
            best = (S2, k, q2)
    return best


# --------------------------------------------------------------------------------------------- layers

def layer(kind, p, W, H, colour, opacity):
    x, y, lw, lh, th = p
    return dict(type=kind, x=float(np.clip(x / W, 0, 1)), y=float(np.clip(y / H, 0, 1)),
                width=float(np.clip(math.exp(lw) / W, 10 / 378, 680 / 378)),
                height=float(np.clip(math.exp(lh) / H, 10 / 558, 1004 / 558)),
                rotation=math.degrees(th) % 360 % 360, color=card.PALETTE[colour], opacity=float(opacity))


def grow(p, d):
    q = np.array(p, np.float64)
    q[2] = math.log(math.exp(q[2]) + 2 * d)
    q[3] = math.log(math.exp(q[3]) + 2 * d)
    return q


def nearest(a, W, H):
    return np.asarray(Image.fromarray(np.asarray(a, np.uint8)).resize((W, H), Image.Resampling.NEAREST))


# --------------------------------------------------------------------------------------------- build

class Scene:
    """Per-pixel state at the work size: part and tone of each pixel, and what currently shows there."""

    def __init__(self, fl, W, H, orig=None):
        self.W, self.H = W, H
        self.tone = nearest(fl['tones'], W, H).astype(np.int64)
        tp = np.asarray(fl['tone_part'], np.int64)
        self.part = tp[self.tone]
        self.tone_part = tp
        self.pal = np.asarray(fl['palette'], np.float32)
        self.shown = np.full((H, W), BG, np.int64)     # part whose colour shows (background square first)
        self.shown_tone = np.full((H, W), -1, np.int64)
        self.lab = rgb2lab(self.pal / 255)
        # the original picture at the work size, for colours (likeness): line pixels are not colour samples
        self.orig = None
        if orig is not None:
            o = orig.convert('RGB') if hasattr(orig, 'convert') else Image.fromarray(np.asarray(orig, np.uint8))
            self.orig = np.asarray(o.resize((W, H), Image.Resampling.BOX), np.float32)
            ln = np.asarray(fl.get('lines', np.zeros((1, 1), bool)), np.uint8) * 255
            det = np.asarray(fl.get('detail', np.zeros((1, 1), bool)), np.uint8) * 255
            self.clean = ~(np.asarray(Image.fromarray(np.maximum(ln, det)).resize((W, H), Image.Resampling.BOX)) > 40)

    def colour(self, tones, where):
        """Colour of a material: the median of the original picture over its pixels (line-free), or the flat
        tone colour without the original."""
        if self.orig is not None:
            m = where & np.isin(self.tone, tones) & self.clean
            if m.sum() >= 6:
                return np.median(self.orig[m], 0)
        return self.pal[tones[0]]

    def correct(self):
        p, s = self.part, self.shown
        return (s == p) | (np.isin(p, FACESET) & (s == FACE)) | ((p == FX) & (s == BG))

    def gain(self, Q, later, sec_tone=None, restrict=None, hair_later=None):
        """Gain map of a shape for parts Q. later: parts painted by a later step. sec_tone: a secondary
        colour area (main tone, member tones) inside Q instead of Q's base colour, limited to restrict."""
        part = self.part
        ok = self.correct()
        same = np.isin(part, Q)
        g = np.zeros(part.shape, np.float32)
        lat = np.isin(part, later) & ~same
        g[lat] = LATER
        if HAIR in later and HAIR not in Q:
            g[lat & (part == HAIR)] = LATER_HAIR if hair_later is None else hair_later
        rest = ~same & ~lat
        g[rest & ok] = DONE
        g[rest & ~ok] = WRONG
        g[(part == BG) & ok] = SCENE
        g[part == FX] = EFFECT
        if sec_tone is None:
            g[same & ~ok] = TODO
        else:
            main, members = sec_tone
            mine = same & np.isin(self.tone, members)
            if restrict is not None:
                mine &= restrict
            g[same & ok] = SEC_SAME
            g[mine & (self.shown_tone != main)] = TODO
            g[mine & (self.shown_tone == main)] = 0.
        return g, same

    def paint(self, cov, Q0, tone):
        c = cov > .5
        self.shown[c] = Q0
        self.shown_tone[c] = tone


def below_eyes(part):
    """Mask of the pixels below the eye line (the line through both eye centres, or the face's upper third
    without eyes), on the side of the mouth and chin."""
    H, W = part.shape
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    F = np.isin(part, FACESET)
    if not F.any():
        return np.zeros((H, W), bool)
    fy, fx = np.nonzero(F)
    ey, ex = np.nonzero(part == EYES)
    if len(ey) >= 8:
        mid = np.median(ex)
        L, R = ex < mid, ex >= mid
        if L.sum() >= 3 and R.sum() >= 3 and abs(ex[R].mean() - ex[L].mean()) > 4:
            p0 = np.array([ex[L].mean(), ey[L].mean()]); p1 = np.array([ex[R].mean(), ey[R].mean()])
        else:
            p0 = np.array([ex.mean() - 5, ey.mean()]); p1 = np.array([ex.mean() + 5, ey.mean()])
    else:
        y0 = np.percentile(fy, 5) + .3 * (np.percentile(fy, 98) - np.percentile(fy, 5))
        p0, p1 = np.array([0., y0]), np.array([W, y0])
    d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-6)
    n = np.array([-d[1], d[0]])
    if n[1] < 0:
        n = -n                                  # normal pointing down the face (towards the chin)
    s = (xx - p0[0]) * n[0] + (yy - p0[1]) * n[1]
    depth = max(float(((fx - p0[0]) * n[0] + (fy - p0[1]) * n[1]).max()), 1.)
    return s > .2 * depth


def jaw_band(part):
    """The jaw and the chin: face pixels near the face's edge below the eye line (whatever lies beyond:
    neck, clothing, background or hair hanging beside the jaw) and the pixels just outside it."""
    F = np.isin(part, FACESET)
    low = below_eyes(part)
    nb = ~F & ~np.isin(part, (ACC,))
    inside = F & dilate(nb, JAW_R) & low
    outside = nb & dilate(F, JAW_R) & dilate(low & F, JAW_R + 1)
    return inside, outside


MATERIAL_DE = 22.   # tones closer than this (Lab, lightness counted half) are one material (lit + shadow)


def materials(sc, T, Q0):
    """Tones of part Q0 under T grouped into materials, biggest first: [(member tones, main tone, area)].
    A material that reaches the part's outer edge counts more: the uniform around a collar plate is the
    base, the plate is painted over it."""
    sel = T & (sc.part == Q0)
    if not sel.any():
        sel = T
    cnt = np.bincount(sc.tone[sel], minlength=len(sc.pal)).astype(np.float64)
    rimc = np.zeros_like(cnt)
    if Q0 in (CLOTH, ACC):   # not for hair and skin: their rims are rim light
        rim = sel & dilate(~np.isin(sc.part, (Q0, ACC) if Q0 != ACC else (Q0,)), 2)
        rimc = np.bincount(sc.tone[rim], minlength=len(sc.pal)).astype(np.float64)
    lab = sc.lab * np.array([.5, 1., 1.])
    groups = []
    for j in np.argsort(-cnt):
        if cnt[j] <= 0:
            break
        for g in groups:
            if np.linalg.norm(lab[j] - lab[g[1]]) < MATERIAL_DE:
                g[0].append(int(j))
                break
        else:
            groups.append([[int(j)], int(j)])
    out = [(g[0], g[1], float(cnt[g[0]].sum()), float(cnt[g[0]].sum() + 2 * rimc[g[0]].sum())) for g in groups]
    out.sort(key=lambda g: -g[3])
    return [(m, main, area) for m, main, area, _ in out]


def secondary_tones(sc, T, Q0, mats, nmax, min_de):
    """Other main colour areas of a part (materials after the base): big enough and clearly different from
    the base colour. Returns [(main tone, member tones)]."""
    if nmax == 0 or len(mats) < 2:
        return []
    total = sum(a for _, _, a in mats)
    base = mats[0][1]
    out = []
    for members, main, area in mats[1:]:
        if area < max(30, .06 * total) or np.linalg.norm(sc.lab[main] - sc.lab[base]) < min_de:
            continue
        out.append((main, members))
        if len(out) >= nmax:
            break
    return out


def head_crown(part):
    """Where hair strands radiate from before the face is fitted: above the face centre."""
    fy, fx = np.nonzero(np.isin(part, FACESET))
    if len(fy) > 20:
        h = np.percentile(fy, 98) - np.percentile(fy, 5)
        return np.array([fx.mean() + .5, fy.mean() + .5 - .45 * h])
    hy, hx = np.nonzero(part == HAIR)
    if len(hy):
        return np.array([hx.mean() + .5, np.percentile(hy, 30)])
    return np.array([part.shape[1] / 2, part.shape[0] / 4])


def front_crown(part, p):
    """Where the bangs radiate from, given the face balloon p: a quarter of the way from the top of the head
    (the farthest hair along the face axis, near the axis) down to the face centre."""
    tipd = np.array([-math.sin(p[4]), math.cos(p[4])])
    c = np.array(p[:2])
    ys, xs = np.nonzero(part == HAIR)
    if len(ys) == 0:
        return c - tipd * .45 * math.exp(p[3])
    v = np.stack([xs + .5 - c[0], ys + .5 - c[1]], 1)
    up = -(v @ tipd)
    perp = np.abs(v @ np.array([-tipd[1], tipd[0]]))
    near = perp < .25 * math.exp(p[2])
    top = float(up[near].max()) if near.any() else .45 * math.exp(p[3])
    return c - tipd * .75 * max(top, .3 * math.exp(p[3]))


def hair_crescents(sc, recs, later, W, H, nmax=None):
    """Hair strand crescents over the hair masses and front locks: each hair tone clearly darker or lighter
    than the base gets thin crescents (moonCurve / moonEdge / triangle) in black or white + a tint of its hue."""
    nmax = CRESCENTS if nmax is None else nmax
    entry = dict(step='strands', areas=[])
    hair = sc.part == HAIR
    if hair.sum() < 50 or nmax <= 0:
        return entry
    cnt = np.bincount(sc.tone[hair], minlength=len(sc.pal))
    base = int(cnt.argmax())
    tones = []
    for t in np.argsort(-cnt):
        if cnt[t] < 20:
            break
        if np.linalg.norm(sc.lab[t] - sc.lab[base]) < CRESCENT_DE or any(
                np.linalg.norm(sc.lab[t] - sc.lab[u]) < 8 for u, _ in tones):
            continue
        members = [int(u) for u in np.flatnonzero(cnt >= 1) if np.linalg.norm(sc.lab[u] - sc.lab[t]) < 8]
        tones.append((int(t), members))
        if len(tones) == 2:
            break
    per = [nmax - nmax // 2, nmax // 2] if len(tones) == 2 else [nmax]
    for (t, members), quota in zip(tones, per):
        cols, err = crescent_colour(sc.colour([t], hair))
        area = dict(colour=[card.PALETTE[c] for c, _ in cols], lab_err=round(err, 1), shapes=[])
        skip = np.zeros(hair.shape, bool)
        placed = tries = 0
        while placed < quota and tries < quota + 4:
            tries += 1
            g, _ = sc.gain((HAIR,), later, sec_tone=(t, members), restrict=hair)
            todo = (g == TODO) & np.isin(sc.tone, members) & ~skip
            left = int(todo.sum())
            if left < 8:
                break
            m = main_piece(todo)
            if m.sum() < 5:
                break
            r = best_shape(g, m, CRESCENT_KINDS, whole=todo, top=3)
            if r is None or r[0] < max(6., .02 * left):
                skip |= m
                continue
            S, kind, p = r
            placed += 1
            sc.paint(coverage(kind, p, W, H), HAIR, t)
            recs.append(dict(step='strands', kind=kind, p=p, cols=cols, twin=False, secondary=True, gain=float(S)))
            area['shapes'].append(dict(kind=kind, gain=round(float(S), 1), left=left))
        if area['shapes']:
            entry['areas'].append(area)
    return entry


def assemble(recs, W, H, d, line):
    """Layers and ties from shape records, per step: outline twins of the base shapes, their fills (+tints),
    then the secondary colour areas. Twins drawn before all fills show only on the outer edge of the union."""
    layers, ties, tags = [], [], []
    steps = []
    for r in recs:
        if r['step'] not in steps:
            steps.append(r['step'])
    for st in steps:
        base = [r for r in recs if r['step'] == st and not r['secondary']]
        sec = [r for r in recs if r['step'] == st and r['secondary']]
        first = len(layers)
        tw = [r for r in base if r['twin']]
        for r in tw:
            layers.append(layer(r['kind'], grow(r['p'], d), W, H, BLACK, TWIN_OPACITY))
            ties.append([None, 'twin', line])
            tags.append(st + ':outline')
        for r in base + sec:
            fi = len(layers)
            for k, (c, a) in enumerate(r['cols']):
                layers.append(layer(r['kind'], r['p'], W, H, c, a))
                ties.append([-1, 'self', 0.] if k == 0 else [fi, 'tint', 0.])
                tags.append(st + (':area' if r['secondary'] else ':fill') + (':tint' if k else ''))
            if r['twin']:
                ties[first + next(i for i, x in enumerate(tw) if x is r)][0] = fi
    return layers, [tuple(t) for t in ties], tags


def count_layers(recs):
    return sum(len(r['cols']) + int(r['twin']) for r in recs)


def build_from_flat(fl, orig=None, W=126, H=186, line=LINE, refine_steps=120, refine_size=(189, 279),
                    max_layers=MAX_LAYERS, refine_to='flat', seed=7, notify=None, allowed=None, face_cover=None):
    """Big-form layers from flatten.flatten_layers' result. Returns (layers, info).

    orig: the original picture (PIL, same framing). When given, colours are taken from it (median over each
    flat tone region): likeness is measured against the original. refine() aligns the edges against the flat
    picture (refine_to='flat', crisp edges and drawn lines) or the original (refine_to='orig').
    info: build log per step, ties (for refine and for locking in the app), tags (step of every layer), timings."""
    t0 = time.perf_counter()
    global _RNG, _ALLOWED
    _RNG = np.random.default_rng(seed)   # reproducible: the same picture always gives the same base
    _ALLOWED = None if allowed is None or np.all(allowed) else np.asarray(allowed, bool)
    sc = Scene(fl, W, H, orig)
    d = line * W / 378           # rim width in work px
    recs, log = [], []

    # 1. background: one flat scene colour
    bt = fl.get('background_tone')
    bt = -1 if bt is None else int(bt)
    if bt < 0:
        # no background tone (the character fills the frame): the commonest tone of the card's outer band
        band = np.zeros((H, W), bool)
        band[:3] = band[-3:] = True
        band[:, :3] = band[:, -3:] = True
        m = band & (sc.part == BG) if (band & (sc.part == BG)).sum() > 20 else band
        bgc = sc.pal[int(np.bincount(sc.tone[m]).argmax())]
    else:
        bgc = sc.pal[bt]
    cols, err = colour_layers(bgc)
    recs.append(dict(step='background', kind='square', p=np.array([W / 2, H / 2, math.log(1.02 * W), math.log(1.02 * H), 0.]),
                     cols=cols, twin=False, secondary=False, gain=np.inf))
    log.append(dict(step='background', colour=[card.PALETTE[c] for c, _ in cols], lab_err=round(err, 1)))

    jaw_in, jaw_out = jaw_band(sc.part)
    crown = head_crown(sc.part)
    for si, (name, Q, nmass, kinds, nstrand, nsec, min_de) in enumerate(STEPS):
        later = sorted({q for s in STEPS[si + 1:] for q in s[1]})
        Q0 = Q[0]
        _, same = sc.gain(Q, later)
        T = same & ~sc.correct()
        if T.sum() < 12:
            continue
        mats = materials(sc, T, Q0)
        tone = mats[0][1]
        rgb = sc.colour([tone], T & (sc.part == Q0) if (T & (sc.part == Q0)).any() else T)
        cols, err = colour_layers(rgb)
        # a black outline does not show around a near-black fill: no twin, one layer saved per shape
        twin = float(np.dot(rgb, (.299, .587, .114))) > DARK_FILL
        entry = dict(step=name, target_px=int(T.sum()), colour=[card.PALETTE[c] for c, _ in cols],
                     lab_err=round(err, 1), shapes=[], areas=[])
        if name == 'face' and face_cover is not None:
            # face_build draws the face: take its coverage, so the front hair repaints what it hides
            sc.paint(np.asarray(face_cover, np.float32), FACE, tone)
            entry['external'] = int(np.asarray(face_cover).sum())
            log.append(entry)
            continue
        if name == 'front':     # strand tips where hair lies over face, skin or clothing
            free = (sc.part == HAIR) & dilate(np.isin(sc.part, FACESET + (SKIN, CLOTH)), 1)
        else:                   # tips of the outer silhouette
            free = (sc.part == HAIR) & dilate(np.isin(sc.part, (BG, FX, SKIN, CLOTH)), 1)
        skip = np.zeros((H, W), bool)   # pieces no strand could take
        placed, tries = 0, 0
        while placed < nmass + nstrand and tries < nmass + nstrand + 4:
            tries += 1
            strand = placed >= nmass
            g, same = sc.gain(Q, later, hair_later=FACE_HAIR if name == 'face' else None)
            if name == 'face':
                g = g.copy()
                g[(sc.part == HAIR) & below_eyes(sc.part) & (g < 0)] = FACE_HAIR_LOW
                g[jaw_in & (g > 0)] += JAW_IN
                g[jaw_out] += JAW_OUT
            todo = same & ~sc.correct()
            left = int(todo.sum())
            if left < 12 or (todo & ~skip).sum() < 6:
                break
            m = main_piece(todo & ~skip)
            if m.sum() < 6:
                break
            if name == 'face':
                r = best_shape(g, m, (), extra=face_inits(same), short=16, long=70, top=3, keep=6, jitter=8,
                               axis=(None, FACE_DEV))
            elif strand:
                r = best_shape(g, m, LOCKS, extra=strand_inits(m, crown, free), top=3, axis=(crown, STRAND_DEV))
            else:
                r = best_shape(g, m, kinds, whole=todo)
            if r is None:
                break
            S, kind, p = r
            if name != 'face' and S < max(10., (.025 if strand else .05) * left):
                skip |= m       # this piece is not worth a shape; try the next one
                continue
            placed += 1
            sc.paint(coverage(kind, p, W, H), Q0 if name != 'face' else FACE, tone)
            recs.append(dict(step=name, kind=kind, p=p, cols=cols, twin=twin or name == 'face', secondary=False,
                             gain=np.inf if name == 'face' else float(S)))
            entry['shapes'].append(dict(kind=kind, gain=round(float(S), 1), left=left, strand=strand))
            if name == 'face':
                crown = front_crown(sc.part, p)
        # secondary colour areas over the base colour
        for st, members in secondary_tones(sc, T, Q0, mats, nsec, min_de):
            c2, e2 = colour_layers(sc.colour([st], T & (sc.part == Q0)))
            area = dict(colour=[card.PALETTE[c] for c, _ in c2], lab_err=round(e2, 1), shapes=[])
            for k in range(2):
                g, _ = sc.gain(Q, later, sec_tone=(st, members), restrict=T)
                todo = (g == TODO) & np.isin(sc.tone, members)
                left = int(todo.sum())
                if left < 10:
                    break
                m = main_piece(todo)
                if m.sum() < 6:
                    break
                r = best_shape(g, m, BODY if name not in ('front', 'hair') else LOCKS + ('circle', 'halfCircle'), whole=todo)
                if r is None or r[0] < max(8., .25 * left if k == 0 else .4 * left):
                    break
                S, kind, p = r
                sc.paint(coverage(kind, p, W, H), Q0, st)
                recs.append(dict(step=name, kind=kind, p=p, cols=c2, twin=False, secondary=True, gain=float(S)))
                area['shapes'].append(dict(kind=kind, gain=round(float(S), 1), left=left))
            if area['shapes']:
                entry['areas'].append(area)
        log.append(entry)
        if name == 'front':
            log.append(hair_crescents(sc, recs, later, W, H))
        if notify:
            notify(name, count_layers(recs))
    # the weakest shapes go when the base is over its layer budget
    pruned = []
    while count_layers(recs) > max_layers:
        j = min(range(len(recs)), key=lambda i: recs[i]['gain'] * (FRONT_KEEP if recs[i]['step'] in ('front', 'strands') else 1.))
        if not np.isfinite(recs[j]['gain']):
            break
        pruned.append(dict(step=recs[j]['step'], kind=recs[j]['kind'], gain=round(recs[j]['gain'], 1)))
        recs.pop(j)
    layers, ties, tags = assemble(recs, W, H, d, line)
    t_build = time.perf_counter() - t0
    info = dict(log=log, ties=ties, tags=tags, pruned=pruned, build_s=round(t_build, 2), work=(W, H), shown=sc.shown.copy(),
                part=sc.part.copy())
    if refine_steps and (orig is not None or fl.get('image') is not None):
        t1 = time.perf_counter()
        target = (orig.convert('RGB') if hasattr(orig, 'convert') else Image.fromarray(np.asarray(orig, np.uint8))) \
            if orig is not None and (refine_to == 'orig' or fl.get('image') is None) else Image.fromarray(np.asarray(fl['image'], np.uint8))
        wmap = refine_weights(fl, *refine_size)
        # the face keeps the jaw/chin of its edge-aware fit (the picture's shading and lines pull it off)
        fixed = {i for i, t in enumerate(tags) if t.startswith('face:')}
        layers, loss = refine(layers, ties, target, steps=refine_steps, W=refine_size[0], H=refine_size[1], weights=wmap,
                              fixed=fixed)
        info.update(refine_s=round(time.perf_counter() - t1, 2), refine_loss=round(float(loss), 5))
    info['total_s'] = round(time.perf_counter() - t0, 2)
    return layers, info


_META_PART = {'hair': 'hair', 'front': 'hair', 'strands': 'hair', 'skin': 'skin', 'clothing': 'clothing', 'face': 'face',
              'accessory': 'accessory', 'background': 'background'}


def build_forms(ctx, budget=60, face=True, refine_steps=120):
    """PLAN 4b module contract: big forms from paint_ctx.build_ctx(plan) -> (layers, meta).

    layers: card.json dicts in draw order WITHOUT the background (ctx['background'] is drawn first): back hair
    masses, skin (neck, arms), clothing, the face outline+fill (face=True), front hair, accessories.
    meta per layer: {part, role (outline|fill|tint), lock: True, group (painter step), front (bool: drawn
    over the face; the pipeline inserts face_build's face outline+fill before these)}.
    budget: at most this many layers, not counting the face when face=False (face_build draws it)."""
    fl = ctx['flat']
    if fl is None:
        from flatten import flatten_layers
        fl = flatten_layers(ctx['ref'], P=ctx['P'], border_scene=True, scene=ctx.get('scene'))
    cover = None
    if not face and ctx.get('face_layers'):
        # coverage of face_build's face outline/fill at the work size (126 x 186)
        black = [dict(l, color='#000000', opacity=1.) for l in ctx['face_layers']]
        ground = np.asarray(render.render([], KIT / 'shapes', (126, 186)), np.float32)[..., :3].mean(-1)
        cover = 1 - np.asarray(render.render(black, KIT / 'shapes', (126, 186)), np.float32)[..., :3].mean(-1) / ground > .5
    layers, info = build_from_flat(fl, ctx['ref'], max_layers=budget + 1 + (0 if face or cover is not None else 3),
                                   refine_steps=refine_steps, allowed=ctx.get('allowed'), face_cover=cover)
    out, meta = [], []
    for l, t in zip(layers, info['tags']):
        bits = t.split(':')
        if bits[0] == 'background' or (bits[0] == 'face' and not face):
            continue
        role = 'tint' if bits[-1] == 'tint' else 'outline' if bits[1] == 'outline' else 'fill'
        out.append(l)
        meta.append(dict(part=_META_PART[bits[0]], role=role, lock=True, group=bits[0],
                         front=bits[0] in ('front', 'strands', 'accessory')))
    return out, meta


# --------------------------------------------------------------------------------------------- refine

def refine_weights(fl, W, H):
    """Error weights for refine(): effects ignored, eyes and mouth nearly ignored (later phases draw them; hair
    must not be dragged over dark eye pixels), the jaw/chin band counted 4x."""
    tone = nearest(fl['tones'], W, H).astype(np.int64)
    part = np.asarray(fl['tone_part'], np.int64)[tone]
    w = np.ones((H, W), np.float32)
    jin, jout = jaw_band(part)
    w[jin | jout] = 4.
    det = nearest(np.asarray(fl['detail'], np.uint8), W, H) > 0
    w[np.isin(part, (EYES, MOUTH)) | det] = .1
    w[part == FX] = 0.
    return w


def refine(layers, ties, ref, steps=120, W=189, H=279, lr=(.5, .5, .015, .015, .015), weights=None, notify=None,
           fixed=()):
    """Joint refinement of the big forms against a picture, with the kit's exact renderer (joint.c).

    Opacity and colours stay as built. Outline twins and tints stay tied to their fill: same centre and
    angle, the twin a fixed number of pixels larger. So every gradient that touches a twin moves its fill,
    and the dark rim is pulled onto the drawn contour (the jaw, the chin) instead of fading.
    ties[i] = (parent index or -1, 'self' | 'twin' | 'tint', line width in card pixels). Layer 0 (the
    background) and the layers in `fixed` stay where they are."""
    s = joint.Stack(layers, W, H)
    n = len(layers)
    target = np.ascontiguousarray(np.asarray(ref.convert('RGB').resize((W, H), Image.Resampling.LANCZOS), np.float32) / 255)
    target = joint.to_space(target)
    wmap = np.ones((H, W), np.float32) if weights is None else np.ascontiguousarray(weights, np.float32)
    free = np.array([t[1] == 'self' and i > 0 and i not in fixed for i, t in enumerate(ties)])
    m = np.zeros((n, 5)); v = np.zeros((n, 5))
    rate = np.array(lr) * np.array([W / 189, W / 189, 1, 1, 1])
    scale = W / 378

    def sync():
        for i, (par, kind, line) in enumerate(ties):
            if par < 0:
                continue
            s.p[i, [0, 1, 4]] = s.p[par, [0, 1, 4]]
            if kind == 'twin':
                s.p[i, 2] = math.log(math.exp(s.p[par, 2]) + 2 * line * scale)
                s.p[i, 3] = math.log(math.exp(s.p[par, 3]) + 2 * line * scale)
            else:
                s.p[i, 2:4] = s.p[par, 2:4]

    sync()
    best = (float('inf'), s.p.copy())
    for t in range(1, steps + 1):
        C = s.forward()
        d = C - target
        L = float(np.sum(wmap[..., None] * d * d)) / d[..., 0].size
        if L < best[0]:
            best = (L, s.p.copy())
        g = s.backward(2 * wmap[..., None] * d / d[..., 0].size)[:, :5]
        for i, (par, kind, line) in enumerate(ties):
            if par < 0:
                continue
            gi = g[i].copy()
            if kind == 'twin':
                for k in (2, 3):
                    e = math.exp(s.p[par, k])
                    gi[k] *= e / (e + 2 * line * scale)
            g[par] += gi
        g[~free] = 0
        m = .9 * m + .1 * g; v = .99 * v + .01 * g * g
        mh = m / (1 - .9 ** t); vh = v / (1 - .99 ** t)
        decay = .5 * (1 + math.cos(math.pi * (t - 1) / steps)) * .9 + .1
        s.p[:, :5] -= free[:, None] * rate * decay * mh / (np.sqrt(vh) + 1e-12)
        s.clamp(); sync()
        if notify and t % 50 == 0:
            notify(t, L)
    C = s.forward()
    d = C - target
    L = float(np.sum(wmap[..., None] * d * d)) / d[..., 0].size
    if L < best[0]:
        best = (L, s.p.copy())
    s.p = best[1]
    out = s.layers()
    for o, l in zip(out, layers):  # colours and opacities exactly as built
        o['color'], o['opacity'] = l['color'], l['opacity']
    return out, best[0]


if __name__ == '__main__':
    import evaluate
    evaluate.main()
