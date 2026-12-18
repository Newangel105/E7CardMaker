"""Optional major-form pass for the Studio portrait search.

The experimental painter is loaded only on demand.
The caller owns the E7_BIGFORMS switch, competing fits and final judging.
"""
import time

import numpy as np
from PIL import Image, ImageFilter

from common import as_card


def _painter():
    import bigforms
    return bigforms


def _fit(plan, P, painter):
    from flatten import flatten_layers
    scene = (getattr(plan, 'character', None) or {}).get('scene')
    region = flatten_layers(plan.target, P=P, border_scene=True, scene=scene)
    return painter.build_from_flat(region, orig=plan.target, refine_to='orig')


# Index in the Studio part map. Eyes and mouth are painted *over* the face later.
_PART = {'background': 0, 'hair': 1, 'face': 2, 'skin': 5, 'clothing': 6,
         'front': 1, 'strands': 1, 'accessory': 7}


def _groups(layers, info):
    """The painter stacks all outlines before fills. A group need not be contiguous."""
    ties = info['ties']
    if len(ties) != len(layers) or len(info['tags']) != len(layers):
        raise ValueError('incomplete painter stack')
    owner = []
    for i, (parent, kind, _) in enumerate(ties):
        if kind == 'self' and parent == -1:
            owner.append(i)
        elif kind in ('tint', 'twin') and 0 <= parent < len(layers) and ties[parent][1] == 'self':
            owner.append(parent)
        else:
            raise ValueError('unbound outline or tint')
    roots = [i for i, p in enumerate(owner) if p == i]
    if not roots or roots[0] != 0 or not info['tags'][0].startswith('background:'):
        raise ValueError('background expected first')
    return roots, np.asarray(owner)


def _expand(mask):
    return np.asarray(Image.fromarray(mask.astype('uint8')).filter(ImageFilter.MaxFilter(5))) > 0


def _taper(painter, layers, info, roots, owner, names, masks, colours, ref, probs):
    """Refit rounded foreground hair as a tapered crescent.

    Score the change against the actual underlying fill. Suppress spill
    onto brows and eyes. A replacement moves all its tied layers together.
    """
    from reallocate import W, H, _alpha
    canvas = np.zeros((H, W), np.int16)
    # The isolated painter also jitters the starting geometry of its base
    # shapes. Use a fresh stream so a replay from a cached base is identical.
    painter._RNG = np.random.default_rng(7)
    changed = []
    for i in roots:
        m = masks[i]
        l = layers[i]
        if (names[i] == 'front' and l['type'] == 'balloon'
                and l['height'] * H < 2.8 * l['width'] * W and m.mean() > .005):
            near = np.asarray(Image.fromarray(m.astype('uint8')).filter(ImageFilter.MaxFilter(31))) > 0
            desired = m & (probs[1] > .50)
            if desired.sum() >= 30:
                delta = (np.abs(ref - colours[canvas]) - np.abs(ref - colours[i])).mean(2)
                gain = np.clip(delta, -60, 60) + 35 * probs[1] - 25 - 130 * probs[3]
                gain[~near] = -100.
                # A line may pass over back hair, but should follow the original
                # lock rather than a different one of the same colour.
                gain[~m] = np.minimum(gain[~m], 8)
                # The root can extend beneath the later accessory (e.g. a hat)
                # or into previously drawn hair; otherwise a primitive's end shows.
                prior_hair = np.isin(canvas, [j for j in roots if names[j]=='hair'])
                shelter = (prior_hair & (probs[1] > .4)) | (probs[7]>.7)
                gain[shelter & near] = np.maximum(0, gain[shelter & near])
                fit = painter.best_shape(gain, desired, ('moonEdge',), short=12, long=30, jitter=4)
                if fit is not None and fit[0] > 0:
                    _, kind, p = fit
                    trial = painter.coverage(kind, p, W, H) >= .5
                    if (trial & desired).sum() >= .28 * desired.sum():
                        for j in np.flatnonzero(owner == i):
                            _, role, pad = info['ties'][j]
                            prev = layers[j]
                            q = painter.grow(p, pad * W / 378) if role == 'twin' else p
                            c = painter.card.PALETTE.index(prev['color'])
                            layers[j] = painter.layer(kind, q, W, H, c, prev['opacity'])
                        masks[i] = m = _alpha(layers[i]) >= .5
                        changed.append(kind)
        canvas[m] = i
    return changed


def _select(layers, info, target, P, budget, painter):
    """Measure whole forms in context. Later fills hide earlier ones.

    An outline/base/tint is one decision. On each deletion, recompute which
    older surface it exposes. A small lock must touch a larger mass of hair.
    """
    from reallocate import W, H, _alpha
    layers = list(layers)
    roots, owner = _groups(layers, info)
    names = {i: info['tags'][i].split(':')[0] for i in roots}
    part = {i: _PART[names[i]] for i in roots}
    # A cheap ownership pass uses only opaque fills. Nominal colour includes
    # every co-registered tint, while the actual preview still uses the kit.
    masks = {i: _alpha(layers[i]) >= .5 for i in roots}
    colours = np.zeros((len(layers), 3), 'f')
    for layer, i, tie in zip(layers, owner, info['ties']):
        if tie[1] != 'twin':
            c = np.array(list(bytes.fromhex(layer['color'][1:])), 'f')
            colours[i] += layer['opacity'] * (c - colours[i])
    reduced = target.convert('RGB').resize((W, H), Image.Resampling.BOX)
    ref = np.asarray(reduced, 'f')
    # An outline cutting across a solid field is likely to expose its primitive.
    high = np.asarray(reduced.filter(ImageFilter.MaxFilter(5)), 'f')
    low = np.asarray(reduced.filter(ImageFilter.MinFilter(5)), 'f')
    edges = (high - low).max(2) >= 20
    probs = P.reshape(9, H, 2, W, 2).mean((2, 4))
    probs[2] += probs[3] + probs[4]
    # Give identity features to the detail search. Do not lock dark hair
    # fragments just because they approximate a dark iris or an eyebrow.
    weight = 1 - .9 * np.minimum(1, probs[3] + probs[4] + probs[8])
    replacements = _taper(painter, layers, info, roots, owner, names, masks, colours, ref, probs)
    cost = np.bincount(owner)
    kept = list(roots)
    dropped = []
    while True:
        canvas = np.zeros((H, W), np.int16)
        below = canvas.copy()
        for i in kept[1:]:
            m = masks[i]
            below[m] = canvas[m]
            canvas[m] = i
        total = sum(int(cost[i]) for i in kept)
        choices = []
        visible = np.bincount(canvas.ravel(), minlength=len(layers))
        hair = np.isin(canvas, [i for i in kept if part[i] == 1])
        for i in kept[1:]:
            if part[i] == 2:
                continue
            m = canvas == i
            area = int(visible[i])
            share = area / canvas.size
            reason = None
            value = 0.
            if share < .003:
                reason = 'small'
            else:
                p = float(probs[part[i]][m].mean())
                sub = below[m]
                old = np.abs(ref[m] - colours[sub]).mean(1)
                new = np.abs(ref[m] - colours[i]).mean(1)
                gain = float(np.mean((old - new) * weight[m]))
                value = share * (gain + 18 * (p - .5)) / int(cost[i])
                body = names[i] in ('skin', 'clothing')
                same_group = [j for j in kept if names[j] == names[i] and ':fill' in info['tags'][j]]
                if ':area' in info['tags'][i] and not same_group:
                    reason = 'missing base'
                elif names[i] == 'front' and layers[i]['type'] == 'balloon' and (
                        H*layers[i]['height'] < 2.8*W*layers[i]['width']):
                    reason = 'round foreground hair'
                elif p < .50 and not (body and share > .01 and (gain > 35 or (p > .15 and gain > 8))):
                    reason = 'weak part support'
                elif names[i] == 'front' or (part[i] == 1 and share < .045):
                    y, x = np.where(m)
                    axes = np.linalg.eigvalsh(np.cov(x, y))
                    if not np.any(_expand(m) & hair & ~m):
                        reason = 'detached lock'
                    elif layers[i]['type'] == 'balloon' and axes[1] < 4 * axes[0] and share < .04:
                        reason = 'blunt lock'
                if reason is None and share < .045:
                    # Only the edge on top of older forms belongs to this shape.
                    border = _expand(m) & (canvas < i)
                    if border.sum() > 20 and edges[border].mean() < .32:
                        reason = 'unsupported contour'
                if reason is None and (gain < -4 or value < .025):
                    reason = 'low contribution'
            choices.append((reason is None, value, i, reason))
        if not choices:
            break
        valid, value, i, reason = min(choices)
        if valid and total <= budget:
            break
        kept.remove(i)
        dropped.append(dict(group=names[i], reason=reason or 'budget', layers=int(cost[i])))
    face = np.isin(canvas, [i for i in kept if part[i] == 2])
    coverage = float(probs[2][face].sum() / max(float(probs[2].sum()), 1e-8))
    purity = float(probs[2][face].mean()) if face.any() else 0.
    hair_coverage = float(probs[1][hair].sum() / max(float(probs[1].sum()), 1e-8))
    meta = dict(background_layers=int(cost[0]), original_layers=len(layers),
                face_coverage=round(coverage, 3), face_purity=round(purity, 3),
                hair_coverage=round(hair_coverage, 3), groups=[names[i] for i in kept],
                dropped=dropped, tapered=replacements)
    chosen = [l for l, parent in zip(layers, owner) if parent in kept]
    if total > budget or min(coverage, purity) < .68 or hair_coverage < .50:
        return [], dict(meta, background_layers=0, reason='uncertain face or hair')
    as_card(chosen)
    return chosen, meta


def propose(plan, limit):
    """Return a prefix for one experimental pass. An empty list means use normal construction."""
    budget = int(.32 * min(130, limit))
    def skip(why):
        return [], dict(background_layers=0, reason=why)
    if budget < 20 or plan.flat:
        return skip('small budget or existing flat-art anchors')
    if 'background' in getattr(plan, 'instructions', {}).get('prefer', []):
        return skip('keep background requested')
    P = plan.parts(378, 558)
    if P is None or P.shape != (9, 558, 378):
        return skip('part map unavailable')
    P = np.asarray(P, 'f')
    if not np.isfinite(P).all() or P[2].mean() < .065 or P[1].mean() < .08:
        return skip('insufficient portrait coverage')
    start = time.perf_counter()
    try:
        painter = _painter()
        if painter is None:
            return skip('experimental painter unavailable')
        stack, info = _fit(plan, P, painter)
        prefix, meta = _select(stack, info, plan.target, P, budget, painter)
    except (ImportError, OSError, TypeError, ValueError, RuntimeError, KeyError, IndexError) as exc:
        return skip('painter unavailable: ' + str(exc)[:160])
    meta.update(budget=budget, seconds=round(time.perf_counter() - start, 2))
    return prefix, meta
