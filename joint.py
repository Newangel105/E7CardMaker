"""Joint refinement of every card layer at once.

Greedy construction decides one shape at a time and never revisits the stack as a whole.
This module treats the entire stack as one differentiable picture: positions, sizes,
rotations and opacities of all layers move together against the reference, palette
colors are re-solved exactly, and layers that no longer earn their slot are replaced.
Every accepted result is re-measured with the kit's own renderer.
"""
import ctypes as ct, math, os
from pathlib import Path
import numpy as np
from PIL import Image
from common import KIT, card, render

ROOT = Path(__file__).resolve().parent
_dll = ct.CDLL(str(ROOT / 'joint.dll'))
_P = ct.c_void_p
_I = ct.c_int
_dll.forward.argtypes = [_I, _I, _I] + [_P] * 7
_dll.backward.argtypes = [_I, _I, _I] + [_P] * 8
_dll.solve.argtypes = [_I, _I, _I] + [_P] * 11 + [_I, _P, _P, ct.c_float, _P]
for f in (_dll.forward, _dll.backward, _dll.solve):
    f.restype = None

NAMES = list(card.SHAPES)
RGB = np.array([list(bytes.fromhex(c[1:])) for c in card.PALETTE], np.float32) / 255
GROUND = np.array([235, 231, 232], np.float32) / 255

# Colour space of the joint objective. Blending is linear, so a linear transform of palette, canvas and
# target leaves compositing exact and only reweights the error: luminance (r+g+b)/3 plus two opponent
# chroma axes scaled by E7_CHROMA. Plain RGB squared error let irises drift grey (labelled eye pixels:
# orange kept 75 % of its saturation, officer 65 %). E7_CHROMA=1 (default) is the RGB-equivalent
# behaviour of v9; layers added by the greedy search are still chosen in RGB.
CHROMA = float(os.environ.get('E7_CHROMA', '1'))
_OPP = np.array([[1 / 3, 1 / 3, 1 / 3], [.5, -.5, 0], [.25, .25, -.5]], np.float32)
SPACE = None if CHROMA == 1 else (np.diag([1., CHROMA, CHROMA]).astype(np.float32) @ _OPP)


def to_space(a):
    a = np.asarray(a, np.float32)
    return np.ascontiguousarray(a if SPACE is None else a @ SPACE.T, np.float32)


PAL_S, GROUND_S = to_space(RGB), to_space(GROUND)
MIN_W, MAX_W, MIN_H, MAX_H = 10 / 378, 680 / 378, 10 / 558, 1004 / 558


def _ripmaps():
    chunks, off, pos = [], np.zeros(len(NAMES) * 36, np.int32), 0
    for k, kind in enumerate(NAMES):
        m = render.mask(KIT / 'shapes', kind)
        for lu in range(6):
            for lv in range(6):
                a = np.asarray(m.resize((256 >> lu, 256 >> lv), Image.Resampling.BILINEAR), np.float32).ravel() / 255
                off[k * 36 + lu * 6 + lv] = pos
                chunks.append(a)
                pos += a.size
    return np.ascontiguousarray(np.concatenate(chunks)), off


MAPS, OFF = _ripmaps()


def _lvl(size):
    return np.clip(np.floor(np.log2(256 / np.maximum(size, 1e-3))), 0, 5)


class Stack:
    """Continuous parameters of a layer list at one working resolution."""

    def __init__(self, layers, W, H):
        self.W, self.H = W, H
        self.kind = np.array([NAMES.index(l['type']) for l in layers], np.int32)
        self.col = np.array([card.PALETTE.index(l['color'].lower()) for l in layers], np.int32)
        self.p = np.array([[l['x'] * W, l['y'] * H, math.log(l['width'] * W), math.log(l['height'] * H),
                            math.radians(l['rotation']), l['opacity']] for l in layers], np.float64).reshape(-1, 6)

    def __len__(self):
        return len(self.kind)

    def clamp(self):
        W, H, p = self.W, self.H, self.p
        p[:, 0] = np.clip(p[:, 0], 0, W)
        p[:, 1] = np.clip(p[:, 1], 0, H)
        p[:, 2] = np.clip(p[:, 2], math.log(MIN_W * W), math.log(MAX_W * W))
        p[:, 3] = np.clip(p[:, 3], math.log(MIN_H * H), math.log(MAX_H * H))
        p[:, 5] = np.clip(p[:, 5], .01, 1.)

    def pack(self):
        p = self.p
        n = len(p)
        w, h = np.exp(p[:, 2]), np.exp(p[:, 3])
        c, s = np.cos(p[:, 4]), np.sin(p[:, 4])
        L = np.zeros((n, 16), np.float32)
        L[:, 0], L[:, 1], L[:, 2], L[:, 3] = p[:, 0], p[:, 1], w, h
        L[:, 4], L[:, 5], L[:, 6] = c, s, p[:, 5]
        L[:, 7:10] = PAL_S[self.col]
        L[:, 10] = self.kind
        L[:, 11], L[:, 12] = _lvl(w), _lvl(h)
        dx = (np.abs(w * c) + np.abs(h * s)) / 2 + 1
        dy = (np.abs(h * c) + np.abs(w * s)) / 2 + 1
        boxes = np.stack([np.clip(np.floor(p[:, 0] - dx), 0, self.W), np.clip(np.ceil(p[:, 0] + dx), 0, self.W),
                          np.clip(np.floor(p[:, 1] - dy), 0, self.H), np.clip(np.ceil(p[:, 1] + dy), 0, self.H)], 1).astype(np.int32)
        area = np.maximum(0, boxes[:, 1] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 2])
        starts = np.zeros(n, np.int64)
        starts[1:] = np.cumsum(3 * area.astype(np.int64))[:-1]
        return np.ascontiguousarray(L), np.ascontiguousarray(boxes), starts, int(3 * area.sum())

    def forward(self):
        L, boxes, starts, total = self.pack()
        canvas = np.empty((self.H, self.W, 3), np.float32)
        canvas[:] = GROUND_S
        store = np.empty(max(total, 3), np.float32)
        _dll.forward(self.W, self.H, len(L), L.ctypes.data, MAPS.ctypes.data, OFF.ctypes.data, boxes.ctypes.data,
                     starts.ctypes.data, canvas.ctypes.data, store.ctypes.data)
        self._cache = (L, boxes, starts, store)
        return canvas

    def backward(self, G):
        L, boxes, starts, store = self._cache
        G = np.ascontiguousarray(G, np.float32)
        grads = np.zeros((len(L), 6), np.float64)
        _dll.backward(self.W, self.H, len(L), L.ctypes.data, MAPS.ctypes.data, OFF.ctypes.data, boxes.ctypes.data,
                      starts.ctypes.data, store.ctypes.data, G.ctypes.data, grads.ctypes.data)
        # Chain rule to the log-size parametrization.
        grads[:, 2] *= L[:, 2]
        grads[:, 3] *= L[:, 3]
        return grads

    def solve(self, ref, wmap, frozen=None, lo=.01):
        """Exact palette and opacity choice for every layer given all others (top layer first)."""
        self.forward()
        L, boxes, starts, store = self._cache
        A = np.zeros((self.H, self.W, 3), np.float32)
        T = np.ones((self.H, self.W), np.float32)
        out = np.zeros((len(L), 4), np.float64)
        fr = np.zeros(len(L), np.int32) if frozen is None else np.ascontiguousarray(frozen, np.int32)
        cur = np.ascontiguousarray(self.col, np.int32)
        from fit import ALLOWED
        # E7_GREY: the native solve tries the first npal entries, so the allowed ones go first (indices mapped
        # back below); a layer keeps a barred colour only when no allowed one beats it (frozen backdrops).
        order = np.r_[np.flatnonzero(ALLOWED), np.flatnonzero(~ALLOWED)].astype(np.int32)
        rank = np.argsort(order).astype(np.int32)
        pal = np.ascontiguousarray(PAL_S[order])
        cur = np.ascontiguousarray(rank[cur], np.int32)
        _dll.solve(self.W, self.H, len(L), L.ctypes.data, MAPS.ctypes.data, OFF.ctypes.data, boxes.ctypes.data,
                   starts.ctypes.data, store.ctypes.data, np.ascontiguousarray(ref, np.float32).ctypes.data,
                   np.ascontiguousarray(wmap, np.float32).ctypes.data, A.ctypes.data, T.ctypes.data,
                   pal.ctypes.data, int(ALLOWED.sum()), cur.ctypes.data, fr.ctypes.data, lo, out.ctypes.data)
        out[:, 0] = order[out[:, 0].astype(np.int32)]
        self.col = out[:, 0].astype(np.int32)
        self.p[:, 5] = out[:, 1]
        return out

    def layers(self):
        out = []
        for k, col, (x, y, lw, lh, th, op) in zip(self.kind, self.col, self.p):
            op = 1. if op >= .995 else max(.01, round(float(op), 2))
            out.append(dict(type=NAMES[k], x=float(min(1, max(0, x / self.W))), y=float(min(1, max(0, y / self.H))),
                            width=float(min(MAX_W, max(MIN_W, math.exp(lw) / self.W))),
                            height=float(min(MAX_H, max(MIN_H, math.exp(lh) / self.H))),
                            rotation=math.degrees(th) % 360 % 360, color=card.PALETTE[col], opacity=op))
            if out[-1]['rotation'] >= 360:
                out[-1]['rotation'] = 0.
        return out


def seam_fields(ref, wmap):
    """Weights for neighbor differences that should stay flat: where the reference is smooth.
    Penalizing output edges there removes invented seams without fighting the real contours."""
    out = []
    for axis in (0, 1):
        jump = np.linalg.norm(np.diff(ref, axis=axis), axis=2)
        flat = np.clip(1 - jump / .105, 0, 1) ** 2
        wa = np.minimum(np.take(wmap, np.arange(wmap.shape[axis] - 1), axis=axis),
                        np.take(wmap, np.arange(1, wmap.shape[axis]), axis=axis))
        out.append(np.ascontiguousarray((flat * wa)[..., None], np.float32))
    return out


def loss_grad(stack, ref, wmap, edge=0., seams=None, seam=0.):
    C = stack.forward()
    d = C - ref
    n = d.shape[0] * d.shape[1]
    L = float(np.sum(wmap[..., None] * d * d)) / n
    G = 2 * wmap[..., None] * d / n
    if seam and seams is not None:
        for axis, f in zip((0, 1), seams):
            D = np.diff(C, axis=axis)
            L += seam * float(np.sum(f * D * D)) / n
            g = 2 * seam * f * D / n
            if axis == 0:
                G[1:] += g; G[:-1] -= g
            else:
                G[:, 1:] += g; G[:, :-1] -= g
    if edge:
        # Penalize differences between output and reference gradients: aligned edges, no invented seams.
        for axis in (0, 1):
            D = np.diff(d, axis=axis)
            wa = np.minimum(np.take(wmap, np.arange(wmap.shape[axis] - 1), axis=axis),
                            np.take(wmap, np.arange(1, wmap.shape[axis]), axis=axis))[..., None]
            L += edge * float(np.sum(wa * D * D)) / n
            g = 2 * edge * wa * D / n
            if axis == 0:
                G[1:] += g; G[:-1] -= g
            else:
                G[:, 1:] += g; G[:, :-1] -= g
    return L, stack.backward(G), C


def optimize(stack, ref, wmap, steps=200, lr=(.35, .35, .012, .012, .012, .02), edge=0., frozen=None,
             solve_every=50, callback=None, seams=None, seam=0.):
    """Adam over all continuous parameters. Learning rates per (x, y, log w, log h, angle, opacity)."""
    n = len(stack)
    m = np.zeros((n, 6)); v = np.zeros((n, 6))
    b1, b2 = .9, .99
    lr = np.asarray(lr, np.float64) * (stack.W / 189)  # pixel learning rates scale with resolution
    lr[2:] /= (stack.W / 189)
    mask = np.ones((n, 6))
    if frozen is not None:
        mask[np.asarray(frozen, bool)] = 0
    best = (float('inf'), None)
    history = []
    for t in range(1, steps + 1):
        L, g, _ = loss_grad(stack, ref, wmap, edge, seams, seam)
        history.append(L)
        if L < best[0]:
            best = (L, (stack.p.copy(), stack.col.copy()))
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh = m / (1 - b1 ** t); vh = v / (1 - b2 ** t)
        decay = .5 * (1 + math.cos(math.pi * (t - 1) / steps)) * .9 + .1
        stack.p -= mask * lr * decay * mh / (np.sqrt(vh) + 1e-12)
        stack.clamp()
        if solve_every and t % solve_every == 0 and t < steps:
            stack.solve(ref, wmap, frozen)
        if callback and t % 10 == 0:
            callback(t, L)
    L, _, _ = loss_grad(stack, ref, wmap, edge, seams, seam)
    if L < best[0]:
        best = (L, (stack.p.copy(), stack.col.copy()))
    stack.p, stack.col = best[1]
    return best[0], history


# Steps at half size, exchange rounds, steps at full size. Measured on 7 portraits:
# roughly 8 s, 15 s and 30 s on a 6-core desktop CPU.
SETTINGS = {0: (150, 4, 40), 1: (250, 8, 60), 2: (300, 14, 100)}
HALF = (189, 279)


def objective_weights(importance, uniform=.35):
    """Blend the portrait importance map with uniform coverage. Pure importance weighting starved
    backgrounds and large forms in tests; a 35 % uniform share improved 5 of 6 portraits."""
    g = np.asarray(importance, np.float32)
    g = g / max(float(g.mean()), 1e-8)
    return np.ascontiguousarray(uniform + (1 - uniform) * g, np.float32)


def _target(image, W, H):
    return np.ascontiguousarray(np.asarray(image.resize((W, H), Image.Resampling.LANCZOS), np.float32) / 255)


SEAM = 3.  # Seam penalty strength. At 3, the judge's smoothness score no longer drops (tested on 9 portraits).


class Objective:
    """Target, weights and flat-region seam fields at one resolution."""

    def __init__(self, image, importance, W, H, seam=SEAM):
        self.W, self.H, self.seam = W, H, seam
        self.ref_rgb = _target(image, W, H)
        self.ref = to_space(self.ref_rgb)
        self.w = objective_weights(importance(W))
        self.seams = seam_fields(self.ref_rgb, self.w)  # where the picture is smooth, judged in RGB

    def value(self, layers):
        return loss_grad(Stack(layers, self.W, self.H), self.ref, self.w, 0., self.seams, self.seam)[0]

    def refine(self, layers, steps, frozen_n):
        s = Stack(layers, self.W, self.H)
        fr = np.arange(len(s)) < frozen_n
        s.solve(self.ref, self.w, fr)
        optimize(s, self.ref, self.w, steps=steps, solve_every=max(20, steps // 2), frozen=fr,
                 seams=self.seams, seam=self.seam)
        s.solve(self.ref, self.w, fr)
        return s.layers()


def improve(layers, image, importance, budget, quality, rng, predictor=None, frozen_n=0, notify=None, seam=SEAM):
    """Jointly refine a constructed card, fill every free slot, then exchange weak layers.

    image: the fitting target (PIL). importance: callable width -> weight map at that width.
    Returns (layers, log). Only changes that lower the joint objective are kept, and the
    caller must still accept the result with the kit renderer and its own judge."""
    from fit import Search
    say = notify or (lambda text: None)
    s1, rounds, s3 = SETTINGS[quality]
    half = Objective(image, importance, *HALF, seam=seam)
    frozen_n = max(1, frozen_n)
    start = half.value(layers)

    def grow(base, n):
        srch = Search(image, half.W, None, rng, 1, predictor)
        srch.ref = half.ref_rgb.copy()  # the greedy search works in RGB
        srch.weights = half.w.copy()
        srch.load(base)
        out = list(base)
        for _ in range(n):
            l = srch.select()
            if l is None:
                break
            out.append(l)
        return out

    say('Refining every layer together')
    cur = half.refine(layers, s1, frozen_n)
    if half.value(cur) > start:
        cur = list(layers)
    filled = 0
    if len(cur) < budget:
        say('Using the remaining layer slots')
        grown = half.refine(grow(cur, budget - len(cur)), 60, frozen_n)
        filled = len(grown) - len(cur)
        cur = grown
    best = half.value(cur)
    log = dict(objective_start=start, objective_joint=best, filled=filled, seam=seam, rounds=[])
    for r in range(rounds):
        say(f'Exchanging weak layers  ·  round {r + 1} of {rounds}')
        s = Stack(cur, half.W, half.H)
        out = s.solve(half.ref, half.w, np.arange(len(s)) < frozen_n)
        weak = [i for i in np.argsort(out[:, 3]) if i >= frozen_n][:18]
        if len(weak) < 2:
            break
        gone = set(rng.choice(weak, size=min(6, len(weak)), replace=False).tolist())
        trial = [l for i, l in enumerate(s.layers()) if i not in gone]
        trial = half.refine(grow(trial, len(cur) - len(trial)), 60, frozen_n)
        value = half.value(trial)
        accepted = value < best and len(trial) <= budget
        log['rounds'].append(dict(removed=sorted(int(i) + 1 for i in gone), value=value, accepted=accepted))
        if accepted:
            cur, best = trial, value
    say('Aligning edges at full size')
    full = Objective(image, importance, 378, 558, seam=seam)
    final = full.refine(cur, s3, frozen_n)
    if full.value(final) > full.value(cur):
        final = cur
    log.update(objective_end=half.value(final), layers=len(final),
               accepted_rounds=sum(r['accepted'] for r in log['rounds']))
    return final, log