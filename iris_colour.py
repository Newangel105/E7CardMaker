"""Local eye colour refit for existing native layers. No added layers or geometric changes."""
import numpy as np
from PIL import Image
from fit import GROUND, RGB, alpha_tile, card

SIZE = (378, 558)
# RGB loss plus opponent-colour loss inside the predicted eyes.
COLOUR_WEIGHT = 5.
BOOST = .08


def _chroma(rgb):
    return rgb - rgb.mean(axis=-1, keepdims=True)


def _cost(x, weight, colour):
    return x * weight[:, None] + _chroma(x) * colour[:, None]


def _choose(mask, below, old, source, target, visible, eye, cautious):
    """Solve colour and opacity with all lower layers drawn and upper layers held fixed.

    Removing this paint changes the residual by its visible contribution. For each
    palette colour c the new contribution is a * mask * (c - below), linear in opacity a.
    This makes each weighted loss a quadratic. Clamp and round the minimum to native steps.
    """
    goal = target - visible + old
    # Stronger preservation near the edge discourages broad tints bleeding onto the face.
    weight = 1. + 5. * (1. - eye)
    colour = COLOUR_WEIGHT * eye * (.67 + .33 / np.maximum(target.max(1), .2))
    # Fit the reference hue even over a slightly darker/lighter reconstruction.
    # A muted iris with the right brightness is still the wrong colour.
    correction = np.clip((visible.mean(1) + .05)/(target.mean(1) + .05), .75, 1.28)
    goal += .72 * (correction - 1.)[:,None] * _chroma(target) * eye[:,None]
    m = mask[:, None]
    r = _cost(goal, weight, colour) * m
    sq = mask * mask
    b = _cost(below, weight, colour) * sq[:, None]
    linear = RGB @ r.sum(0) - (below * r).sum()
    quadratic = ((RGB * RGB).sum(1) * (weight @ sq)
                 + (_chroma(RGB)**2).sum(1) * (colour @ sq)
                 + (below * b).sum() - 2 * RGB @ b.sum(0))
    a = np.clip(np.round(linear / np.maximum(quadratic, 1.e-7), 2), .01, 1.)
    gains = a * (2 * linear - quadratic * a)
    order = np.argsort(-gains)
    baseline = float((_cost(2 * goal - old, weight, colour) * old).sum())
    for k in order:
        if gains[k] - baseline < .008:
            break
        delta = (m * a[k]) * (RGB[k] - below) - old
        # Inspect actual composites. Even a small piece of a brow extending into hair
        # must not leave a coloured mark there.
        spill = np.abs(delta).max(1) * (1. - eye)
        if spill.max() > .034 or np.sum(spill) > .045 * np.abs(delta).max(1).sum():
            continue
        # A saturated highlight or eyebrow should not get brighter simply because
        # a palette colour is close to the desired hue. Check against the original.
        error = visible - source
        new_error = error + delta
        changed = np.abs(delta).max(1)
        if cautious and changed.max() > .27:
            continue
        colour_gain = (np.abs(_chroma(error)) - np.abs(_chroma(new_error))).sum()
        extra = (np.abs(new_error) - np.abs(error)).sum()
        if cautious and (colour_gain <= 0 or extra > .85 * colour_gain):
            continue
        return int(k), round(float(a[k]), 2), delta
    return None


def _sweep(layers, tiles, source, ref, eye, locked, cautious):
    """Back-to-front render then top-to-bottom exact colour updates through occlusion."""
    low = np.empty_like(ref)
    low[:] = GROUND
    underlying = {}
    for i, (region, mask, _) in enumerate(tiles):
        if i >= locked and (eye[region] * mask).sum() > 2:
            underlying[i] = low[region].copy()
        rgb = RGB[card.PALETTE.index(layers[i]['color'].lower())]
        low[region] += (mask * layers[i]['opacity'])[..., None] * (rgb - low[region])
    before = low.copy()
    through = np.ones_like(eye)
    tried = 0
    updates = 0
    for i in reversed(range(locked, len(layers))):
        region, mask, _ = tiles[i]
        layer = layers[i]
        if i in underlying:
            v = through[region] * mask
            total = v.sum()
            if total > 2 and (eye[region] * v).sum() >= .81 * total:
                sel = v > 1e-5
                m, b = v[sel], underlying[i][sel]
                old = (m * layer['opacity'])[:, None] * (RGB[card.PALETTE.index(layer['color'].lower())] - b)
                result = _choose(m, b, old, source[region][sel], ref[region][sel],
                                 low[region][sel], eye[region][sel], cautious)
                tried += 1
                if result:
                    k, a, delta = result
                    layers[i] = dict(layer, color=card.PALETTE[k], opacity=a)
                    low[region][sel] += delta
                    updates += 1
        through[region] *= 1. - mask * layers[i]['opacity']
    return before, low, tried, updates


def refine(layers, plan, locked=0):
    """Return a new list and JSON diagnostics. No part map or insufficient eye evidence skips safely."""
    out = list(layers)
    log = dict(changed=0, evaluated=0, passes=0)
    if locked >= len(layers):
        return out, log
    P = plan.parts(*SIZE)
    if P is None or P.shape != (9, SIZE[1], SIZE[0]):
        return out, dict(log, reason='no part map')
    eye = np.clip((np.asarray(P[3], np.float32) - .22) / .60, 0., 1.)
    if np.count_nonzero(eye > .8) < 30:
        return out, dict(log, reason='insufficient eye evidence')
    ref = np.asarray(plan.target.convert('RGB').resize(SIZE, Image.Resampling.LANCZOS), np.float32) / 255
    target = np.clip(ref + (BOOST * eye)[..., None] * _chroma(ref), 0., 1.)
    tiles = [alpha_tile(dict(layer, opacity=1.), *SIZE) for layer in layers]
    # A gentle fit and a stronger colour fit compete with the untouched render.
    # Measure each rendered result against the true source, never the boosted target.
    def score(image):
        diff = (image - ref)[inside]
        return float(np.abs(_chroma(diff)).mean() * 255), float(np.abs(diff).mean() * 255)

    inside = eye >= .8
    best = 0.
    log['selected'] = 'unchanged'
    log['options'] = []
    for cautious in (True, False):
        variant = list(layers)
        for sweep in range(3):
            before, after, tried, updates = _sweep(variant, tiles, ref, target, eye, locked, cautious)
            if sweep == 0:
                baseline = before
            log['evaluated'] += tried * len(RGB)
            log['passes'] += 1
            if not updates:
                break
        spill = float(np.max(np.abs(after - baseline).max(2) * (1. - eye)))
        shift = float(np.abs((after - baseline).mean(2)).max())
        colour, error = score(after)
        original_colour, original_error = score(baseline)
        gain = original_colour - colour
        penalty = error - original_error
        # Prioritise chroma 3:1, with a hard cap on overall eye error (RGB units of 255).
        benefit = gain - max(penalty, 0.) / 3
        name = 'conservative' if cautious else 'colour'
        safe = spill <= .04 and shift <= .20 and penalty <= .4
        log['options'].append(dict(name=name, spill=round(spill * 255, 2),
                                   colour_gain=round(gain, 4), extra_rgb=round(penalty, 4),
                                   peak_brightness_change=round(shift * 255, 2), safe=bool(safe)))
        if safe and benefit > best + .005:
            best, out = benefit, variant
            log['selected'] = name
    log['changed'] = sum(a != b for a, b in zip(out, layers))
    return out, log

