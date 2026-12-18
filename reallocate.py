"""Give background and effect layers back to the character (v8).

The card is first built from the untouched image. Each layer is then judged by where its visible area
lands, after occlusion by the layers above it: on the character, on the background, or on effects
(fire, lightning, glow; only when Qwen reports effects). A layer is a whole decision, so small errors
in the character mask do not cut pieces out of the character. Background layers are replaced by one
flat backdrop (none when the card's canvas color works), effect layers are dropped, and the freed slots
are regrown by the joint optimizer toward the intended picture: the character over one color, effects
painted with the surrounding character colors. Background and effect areas are weighted low there, so
new layers go to the face, hair, skin and body. Shapes under the fire, placed earlier, usually already
form the body."""
import math
import os
import numpy as np
from PIL import Image
from common import KIT, render
from character import GROUND

W, H = 189, 279
SHARE = .6  # a layer belongs to the background or the effects when this share of its visible area lands there


def _alpha(layer):
    """Coverage of one layer at W x H, sampled like the kit renderer."""
    a = np.zeros((H, W), np.float32)
    cx, cy = W * layer['x'], H * layer['y']
    w, h = W * layer['width'], H * layer['height']
    ang = math.radians(layer['rotation']); c, s = math.cos(ang), math.sin(ang)
    dx, dy = (abs(w * c) + abs(h * s)) / 2, (abs(h * c) + abs(w * s)) / 2
    x0, x1 = max(0, math.floor(cx - dx)), min(W, math.ceil(cx + dx))
    y0, y1 = max(0, math.floor(cy - dy)), min(H, math.ceil(cy + dy))
    if x1 <= x0 or y1 <= y0:
        return a
    tile = render.mask(KIT / 'shapes', layer['type'])
    small = (min(tile.width, max(1, math.ceil(2 * w))), min(tile.height, max(1, math.ceil(2 * h))))
    if small != tile.size:
        tile = tile.resize(small, Image.Resampling.BILINEAR)
    u, v = tile.width / w, tile.height / h
    x, y = x0 - cx, y0 - cy
    m = (c * u / 2, s * u / 2, tile.width / 2 + (x * c + y * s) * u, -s * v / 2, c * v / 2, tile.height / 2 + (y * c - x * s) * v)
    al = tile.transform(((x1 - x0) * 2, (y1 - y0) * 2), Image.Transform.AFFINE, m, Image.Resampling.BILINEAR)
    a[y0:y1, x0:x1] = np.asarray(al.resize((x1 - x0, y1 - y0), Image.Resampling.BOX), np.float32) / 255 * layer['opacity']
    return a


def visibility(layers):
    """Visible weight of each layer: its coverage times the transparency of everything above it."""
    out = [None] * len(layers)
    T = np.ones((H, W), np.float32)
    for i in range(len(layers) - 1, -1, -1):
        a = _alpha(layers[i])
        out[i] = a * T
        T *= 1 - a
    return out


def _at(a, w, h):
    return np.asarray(Image.fromarray(np.float32(a)).resize((w, h), Image.Resampling.BILINEAR), np.float32)


HIDE = .15  # E7_BG=2: a layer that covers this share of the background hides the one-colour backdrop


def classify(layers, R, painted, hiders=False):
    """'character', 'background', 'effects' or 'hidden' for each layer. hiders=True (E7_BG=2) also calls a
    mostly-character layer 'hider' when its visible area covers HIDE of the background at opacity >= .5:
    the silhouette stage's frame-size squares (shark-hoodie: a black square over 42 % of the background)
    sit on top of the backdrop, so the background was repainted with further layers instead of showing
    the one scene colour."""
    bg = _at(R, W, H) < .5
    fx = (_at(painted, W, H) > .3) & ~bg if painted is not None else np.zeros((H, W), bool)
    nbg = max(float(bg.sum()), 1.)
    kinds = []
    for l, v in zip(layers, visibility(layers)):
        s = float(v.sum())
        if s < 2:  # under two pixels of visible area at 189 x 279
            kinds.append('hidden')
            continue
        b, f = float(v[bg].sum()) / s, float(v[fx].sum()) / s
        kind = 'background' if b >= SHARE else 'effects' if f >= SHARE else 'character'
        if hiders and kind == 'character' and l['opacity'] >= .5 and float(v[bg].sum()) >= HIDE * nbg and bg.mean() > .02:
            kind = 'hider'
        kinds.append(kind)
    return kinds


def backdrop(layer):
    """One square larger than the canvas (palette color at an opacity that mixes the scene's tone with the
    canvas), or None when the canvas color itself is the background."""
    if layer is None:
        return None
    color, opacity = layer
    if opacity < .01 or np.abs(np.asarray(color) - GROUND).max() < 1.5 / 255:
        return None
    return dict(type='square', x=.5, y=.5, width=680 / 378, height=1004 / 558, rotation=0.,
                color='#%02x%02x%02x' % tuple(int(round(c * 255)) for c in color), opacity=float(opacity))


def reallocate(layers, plan, limit, quality, rng, predictor=None, notify=None, anchors=0, anchor_bg=0):
    """Return (layers, log). The caller judges the result against plan.intended before keeping it."""
    a = plan.character
    if a is None or (a['R'] is None and a['painted'] is None):
        return layers, None
    R = a['R'] if a['R'] is not None else np.ones_like(a['E'])
    painted = a['painted'] if a['painted'] is not None and float(a['painted'].mean()) > .002 else None
    one = os.environ.get('E7_BG') == '2' and a['R'] is not None
    kinds = classify(layers, R, painted, hiders=one)
    # A painter mass may consist of an outline, solid and tint. Never prune or
    # move one independently. Only its original scene squares are replaceable.
    if not 0 <= anchor_bg <= anchors <= len(layers):
        raise ValueError('Invalid painter prefix')
    drop = {i for i, k in enumerate(kinds) if i >= anchors and k != 'character'}
    if a['R'] is not None:
        drop.update(range(anchor_bg))
    else:
        anchor_bg = 0
    log = dict(background=kinds.count('background'), effects=kinds.count('effects'), hidden=kinds.count('hidden'))
    if one:
        log['hiders'] = kinds.count('hider')
    if not drop:
        return layers, dict(log, dropped=0)
    from scene_planes import base_layers
    base = base_layers(a)
    if len(layers)-len(drop)+len(base) > limit:
        # Keep the original result rather than splitting a locked pair.
        return layers, dict(log, dropped=0, reason='no room for scene mix')
    start = base + [l for i, l in enumerate(layers) if i not in drop]
    frozen = len(base) + anchors - anchor_bg

    def importance(width):
        g = plan.masks(width)['global_w']
        h = g.shape[0]
        r = _at(R, width, h)
        p = _at(painted, width, h) if painted is not None else 0
        # Background stays flat and costs little; painted-over effects are a guess. New layers go to the character.
        outside = .3
        if one:
            # E7_BG=2: the backdrop already shows the scene colour, so any layer reaching into the
            # background is an error there; a cheap background let regrown layers spill and repaint it.
            outside = 1.
        if a.get('uniform_scene'):
            # Sky behind loose strands and between the chin and collar must
            # match the rest of the sky. A cheap background leaves white wedges.
            outside = 1.15
        return g * (r * (1 - .85 * p) + (1 - r) * outside)

    from joint import improve
    refined, jlog = improve(start, plan.intended, importance, limit, quality, rng, predictor, frozen, notify)
    if a.get('uniform_scene'):
        from scene_planes import coverage
        log.update(scene_before=coverage(layers,a),scene_after=coverage(refined,a),scene_layers=len(base))
    if one:
        # Layers still spent on the background after regrowing (the user wants them on the character).
        after = classify(refined, R, painted, hiders=True)[len(base):]
        log['background_after'] = after.count('background')
        log['hiders_after'] = after.count('hider')
    if anchors:
        log['locked_after'] = frozen
    log.update(dropped=len(drop), backdrop=bool(base), kept=len(start) - len(base), regrown=len(refined) - len(start),
               joint=dict(objective_start=jlog.get('objective_start'), objective_end=jlog.get('objective_end'),
                          accepted_rounds=jlog.get('accepted_rounds')))
    return refined, log
