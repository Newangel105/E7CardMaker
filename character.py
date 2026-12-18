"""Keep the character, drop the surroundings.

A 130-layer card cannot spend layers on scenery or on fire, lightning and glows. By default the
fitting target becomes the character alone over one color. Luminous effects on the body are painted
over with the surrounding character colors when Qwen reports effects. Effects that stick out of the
body become background. The source image and the comparison crop stay unchanged.

Character masks come from ToonOut (BiRefNet fine-tuned for anime characters, MIT). On 9 test portraits
it kept the arms, sleeves and shoulders that SkyTNT's ISNet removed, and it found the character in a
fire-covered frame where ISNet found nothing. It takes about 13 s on a 6-core CPU. When the mask does
not cover the detected face, the background is kept and the result says so."""
from pathlib import Path
import os
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).parent
MODEL = 'birefnet-toonout.onnx'
MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)
_session = None


def model_path():
    for p in (ROOT / 'models' / MODEL, Path(sys.executable).parent / 'models' / MODEL):
        if p.is_file():
            return p
    return None


def _run(im, s=1024):
    """Character probability in [0, 1] at the size of im."""
    global _session
    if _session is None:
        if (ROOT / 'landmark-deps').is_dir():
            sys.path.insert(0, str(ROOT / 'landmark-deps'))
        import onnxruntime as rt
        _session = rt.InferenceSession(str(model_path()), providers=['CPUExecutionProvider'])
    w, h = im.size
    x = (np.asarray(im.convert('RGB').resize((s, s), Image.Resampling.BILINEAR), np.float32) / 255 - MEAN) / STD
    out = _session.run(None, {_session.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[-1][0, 0]
    m = np.clip(out, 0, 1)  # the export applies the sigmoid
    return np.asarray(Image.fromarray(np.float32(m)).resize((w, h), Image.Resampling.BILINEAR), np.float32)

def _plausible(m, center):
    """The mask must hold a sensible share of the frame and cover the face."""
    h, w = m.shape
    share = float(m.mean())
    cx, cy = int(np.clip(center[0], 0, 1) * (w - 1)), int(np.clip(center[1], 0, 1) * (h - 1))
    r = max(2, w // 40)
    face = float(m[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1].mean())
    return share >= .05 and face > .5  # a character filling the whole frame is fine


def find(im, center):
    """Character mask in [0, 1] at the size of im, and how it was found (None when not found)."""
    if model_path() is None:
        return None, 'segmentation model missing'
    m = _run(im)
    if _plausible(m, center):
        return m, 'full frame'
    # Crops around the face were tried as a fallback; on a dark-haired portrait the crop kept the
    # skin and dropped the hair. Keeping the background is the safer failure.
    return None, 'character not separated'


def _box(a, k, axis):
    """Mean over a window of 2k+1 along axis, edges clamped."""
    pad = [(0, 0)] * a.ndim
    pad[axis] = (k + 1, k)
    c = np.cumsum(np.pad(a, pad, mode='edge'), axis=axis, dtype=np.float64)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * k + 1, 2 * k + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return ((hi - lo) / (2 * k + 1)).astype(np.float32)


def _blur(a, sigma):
    """Gaussian blur approximated by three box passes (float precision, no scipy)."""
    a = np.asarray(a, np.float32)
    k = max(1, int(round((np.sqrt(12 * sigma * sigma / 3 + 1) - 1) / 2)))
    for _ in range(3):
        a = _box(_box(a, k, 0), k, 1)
    return a


def _fill(px, support, radii=(58, 29, 14, 7)):
    """Interpolate colors from supported pixels into unsupported ones (coarse to fine)."""
    rgb = None
    for r in radii:
        den = _blur(support, r)
        est = np.stack([_blur(px[..., i] * support, r) for i in range(3)], -1) / np.maximum(den, 1e-4)[..., None]
        if rgb is None:
            default = (px * support[..., None]).sum((0, 1)) / max(float(support.sum()), 1e-4)
            rgb = np.broadcast_to(default, px.shape).copy()
        mix = np.clip((den - .025) * 6, 0, 1)[..., None]
        rgb = np.clip(est * mix + rgb * (1 - mix), 0, 1)
    return rgb


GROUND = np.array([235, 231, 232], np.float32) / 255  # the card's own canvas: a background with no layer


def pick_background(scene, ring, palette, lab=False):
    """The palette color nearest the scene's own dominant color (blue sky stays blue), unless it would
    melt into the character's outline. Preferring the layer-free canvas color turned blue skies and
    purple dusk into gray, which the user rejected."""
    choice = backdrop_mix(scene, palette, lab)
    shown = choice[2]
    if np.linalg.norm(shown - ring) < .2:
        # Too close to the outline: take the nearest mix that separates.
        best = None
        for c in palette:
            for a in np.linspace(.15, 1, 18):
                mix = a * c + (1 - a) * GROUND
                if np.linalg.norm(mix - ring) >= .2:
                    d = np.linalg.norm(mix - scene)
                    if best is None or d < best[0]:
                        best = (d, (c, a, mix))
        if best:
            choice = best[1]
    return choice


def backdrop_mix(scene, palette, lab=False):
    """(palette color, opacity, shown color): one layer over the card's canvas that matches the scene.
    The palette has no muted tones (no lavender for a dusk sky), but a translucent layer over the
    canvas mixes them; RGB-nearest alone picked gray for a purple sky. lab=True (E7_BG=2) judges the
    mix by perceptual distance over a fine opacity grid, so dark and pale scenes keep their hue."""
    if lab:
        target = _lab(scene)
        a = np.r_[np.arange(.01, 1, .01), 1.]
        best = (float(np.linalg.norm(_lab(GROUND) - target)), (GROUND, 0., GROUND))
        for c in palette:
            mix = a[:, None] * c + (1 - a[:, None]) * GROUND
            d = np.linalg.norm(_lab(mix) - target, axis=1)
            i = int(d.argmin())
            if d[i] < best[0]:
                best = (float(d[i]), (c, float(round(a[i], 2)), mix[i]))
        return best[1]
    best = (np.linalg.norm(GROUND - scene), (GROUND, 0., GROUND))
    for c in palette:
        v = c - GROUND
        a = float(np.clip(np.dot(scene - GROUND, v) / max(float(np.dot(v, v)), 1e-6), 0, 1))
        a = 1. if a >= .995 else max(.01, round(a, 2))
        mix = a * c + (1 - a) * GROUND
        d = float(np.linalg.norm(mix - scene))
        if d < best[0]:
            best = (d, (c, a, mix))
    return best[1]


def scene_backdrop(scene, palette):
    """E7_BG=2 backdrop: ([(palette colour, 1.)], shown colour, note): ONE palette colour at full opacity
    (the user's rule, PLAN.md 17 Dec, and the module contract of 18 Dec: background = 1 opaque layer).
    The colour keeps the scene's family: a coloured scene keeps its hue (within 30 degrees, at least half
    its chroma: a blue sky stays blue, purple stays purple, grey never replaces a colour; a dark colour,
    L* < 40, may also go black), a grey or white scene takes a neutral (black, white, grey, the off-white
    #fae6e1), a dark scene (L* < 25) a dark entry. Nearest within the family by Lab distance with the
    hue difference weighted twice. A pale tint the palette cannot show (chroma < 30 and every same-hue
    entry more than 1.5 times as far as the nearest neutral: fresh1's pale green against dark or neon
    greens) takes the neutral. The old translucent
    mixes over the light canvas made black backdrops dark grey (pikachu .75) and white pages pink."""
    pal = np.asarray(palette, np.float64)
    S = _lab(np.asarray(scene, np.float64))
    C_s, h_s = float(np.hypot(S[1], S[2])), float(np.degrees(np.arctan2(S[2], S[1])) % 360)
    fam = 'dark' if S[0] < 25 else 'neutral' if C_s < 8 else 'colour'
    lab = _lab(pal)
    C = np.hypot(lab[:, 1], lab[:, 2])
    turn = np.abs((np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360 - h_s + 180) % 360 - 180)
    # Lab distance with the hue difference counted twice: rukia's dusty pink took peach by plain distance.
    dH = 2 * np.sqrt(C * C_s) * np.sin(np.radians(turn) / 2)
    d = np.sqrt((lab[:, 0] - S[0]) ** 2 + (C - C_s) ** 2 + (2 * dH) ** 2)
    neutral = C < (max(8., C_s + 3) if fam == 'neutral' else 8.)
    if fam == 'colour':
        ok = (C >= max(6., .5 * C_s)) & (turn <= 30)
        if S[0] < 40:
            ok |= lab[:, 0] < 5  # dark stays dark
    elif fam == 'neutral':
        ok = neutral
    else:
        ok = (lab[:, 0] <= max(45., S[0] + 20)) & ((C < 6) | (turn <= 45) | (C_s < 10))
    if not ok.any():
        ok = np.ones(len(pal), bool)
    k = int(np.argmin(np.where(ok, d, np.inf)))
    if fam == 'colour' and C_s < 30:
        j = int(np.argmin(np.where(neutral, d, np.inf)))
        if d[k] > 1.5 * d[j]:
            k = j
    note = '%s #%02x%02x%02x dE %.1f' % ((fam,) + tuple(int(round(v * 255)) for v in pal[k]) + (d[k],))
    return [(pal[k], 1.)], pal[k], note


_XYZ = np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]])
_D65 = np.array([.9505, 1., 1.089])


def _lab(rgb):
    """sRGB in 0..1 (..., 3) -> CIE Lab (D65)."""
    rgb = np.asarray(rgb, np.float64)
    x = np.where(rgb > .04045, ((np.maximum(rgb, 0) + .055) / 1.055) ** 2.4, rgb / 12.92)
    f = x @ _XYZ.T / _D65
    f = np.where(f > .008856, np.cbrt(f), 7.787 * f + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _rgb(lab):
    """CIE Lab -> sRGB in 0..1."""
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    x = np.clip(np.where(f > .206893, f ** 3, (f - 16 / 116) / 7.787) * _D65 @ np.linalg.inv(_XYZ).T, 0, 1)
    return np.where(x > .0031308, 1.055 * x ** (1 / 2.4) - .055, 12.92 * x)


def _wmedian(v, w):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][min(len(v) - 1, int(np.searchsorted(c, c[-1] / 2)))])


def scene_families(px, M, E, P=None):
    """Colour families of what surrounds the character (E7_BG=2). Evidence: pixels both models call
    background (ToonOut + part map union M low and part map P_bg high, no effect) count 1; when those
    cover under 3 % of the frame, pixels only the part map calls background (P_bg > .5; ToonOut kept
    fresh4's dark foliage and occluded's night as character) count .4; the card's outer band counts
    three times. With almost no evidence (frame filled by the character) the frame's outer ring is
    used, least-character pixels first.
    Families are perceptual, so a sky gradient is one group: dark (L* < 30, any hue), one hue family per
    peak of the chroma-weighted hue histogram (+-40 degrees; chroma 5..15 soft), and neutral (grey and
    white together). Returns (families: list of (name, share, weights), lab (H, W, 3), how)."""
    H, W = M.shape
    yy, xx = np.mgrid[:H, :W]
    edge = np.minimum(np.minimum(yy, H - 1 - yy), np.minimum(xx, W - 1 - xx)) / min(H, W)
    band = np.where(edge < .08, 3., 1.)
    calm = E < .3
    pbg = np.clip(P[0], 0, 1) if P is not None else np.clip(1 - M, 0, 1)
    sure = (np.clip(1 - M, 0, 1) * pbg) ** 2 * calm > .25
    likely = (pbg > .5) & calm & ~sure & (sure.mean() < .03)  # only when sure background is scarce:
    w = (sure + .4 * likely) * band                         # shaded's map calls big skin areas background
    how = 'background'
    if (sure | likely).mean() < .005:
        w = ((edge < .03) & calm) * (1.05 - np.clip(M, 0, 1))
        how = 'outer ring'
    lab = _lab(px)
    L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360
    dark = np.clip((30 - L) / 10, 0, 1)
    chrom = (1 - dark) * np.clip((C - 5) / 10, 0, 1)
    neutral = 1 - dark - chrom
    fams = [('dark', w * dark)]
    left = w * chrom
    k = np.exp(-.5 * (np.arange(-6, 7) * 5 / 15.) ** 2)
    edges = (20, 45, 75, 110, 165, 225, 295, 345, 361)  # Lab hue angle -> name (sky blue ~ 230-290)
    names = ('pink', 'red', 'orange', 'yellow', 'green', 'teal', 'blue', 'purple', 'pink')
    for _ in range(3):  # up to three hue families
        if left.sum() < .02 * w.sum():
            break
        hist = np.bincount((hue // 5).astype(int).ravel() % 72, weights=left.ravel(), minlength=72)
        sm = sum(k[i] * np.roll(hist, i - 6) for i in range(13))
        peak = (int(sm.argmax()) + .5) * 5
        near = np.abs((hue - peak + 180) % 360 - 180) < 40
        fams.append((names[int(np.searchsorted(edges, peak, side='right'))], left * near))
        left = left * ~near
    fams.append(('neutral', w * neutral))
    tot = max(float(w.sum()), 1e-9)
    return [(n, float(f.sum()) / tot, f) for n, f in fams], lab, how


def _mode(lab, wt, cell=8., r=15.):
    """Dominant colour of one family: the heaviest coarse Lab cell (with its 26 neighbours), then four
    weighted medians of the pixels within r. A family mixing two tones (officer's navy uniform and pale
    hair) gives one of them, not an invented colour between them."""
    q = np.floor(lab / cell).astype(np.int64)
    keys, inv = np.unique(q, axis=0, return_inverse=True)
    cw = np.bincount(inv.ravel(), weights=wt, minlength=len(keys))
    index = {tuple(k): i for i, k in enumerate(keys.tolist())}
    near = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    sm = [sum(cw[j] for j in (index.get((k[0] + a, k[1] + b, k[2] + c)) for a, b, c in near) if j is not None)
          for k in keys.tolist()]
    c = (keys[int(np.argmax(sm))] + .5) * cell
    for _ in range(4):
        m = np.linalg.norm(lab - c, axis=1) < r
        if wt[m].sum() <= 0:
            break
        c = np.array([_wmedian(lab[m, j], wt[m]) for j in range(3)])
    return c


def scene_color(px, M, E, P=None):
    """E7_BG=2 scene colour, the user's rule (PLAN.md, 17 Dec): ONE flat colour taken from the scene;
    a blue sky stays blue, purple stays purple, dark stays dark, and grey or white only when the scene
    really is grey or white. The largest coloured family (a hue family or dark) wins unless the neutrals
    hold more than twice its share; in the outer-ring fallback dark wins from 25 %. The colour is the
    winning family's dominant tone (_mode). (The coarse 6-level RGB bins of the old rule split orange's
    sky over two bins, so 22 % white glare beat 41 % blue.) Returns (rgb, note)."""
    fams, lab, how = scene_families(px, M, E, P)
    if sum(s for _, s, _ in fams) < 1e-6:
        return np.array([.92, .91, .91]), 'no scene pixels'
    named = dict((n, (n, s, f)) for n, s, f in fams if n in ('dark', 'neutral'))
    colour = max((f for f in fams if f[0] != 'neutral'), key=lambda f: f[1])
    if how == 'outer ring' and named['dark'][1] >= .25:
        colour = named['dark']
    pick = colour if colour[1] >= .5 * named['neutral'][1] and colour[1] >= .05 else named['neutral']
    if pick[1] <= 0:
        pick = colour
    m = pick[2] > 1e-6
    rep = _mode(lab[m], pick[2][m])
    name = pick[0] if pick[0] != 'neutral' else ('white' if rep[0] >= 70 else 'grey')
    rgb = _rgb(rep)
    note = '#%02x%02x%02x %s %d%% (%s; %s)' % (*(int(round(c * 255)) for c in rgb), name, round(pick[1] * 100), how,
                                              ', '.join('%s %d%%' % (n, round(s * 100)) for n, s, _ in fams if s >= .03))
    return rgb, note


def isolate(im, center, keep_background=False, keep_effects=False, palette=None, work=(378, 558), protect=()):
    """Edit the reference itself (v7). Returns (target image, info, painted)."""
    a = analyse(im, center, keep_background, keep_effects, palette, work, protect)
    if a['R'] is None and a['color'] is None:
        return im, a['info'], None
    return _compose(im, a['E'], a['color'], a['R'], a['bg']), a['info'], a['painted']


def analyse(im, center, keep_background=False, keep_effects=False, palette=None, work=(378, 558), protect=()):
    """Masks without editing anything: dict(info, M, E, R, bg, color, painted) at the work size.
    M = character probability, E = effects, R = what stays character after outward effects are dropped,
    bg = background color, color = character colors interpolated under effects, painted = E inside R.
    info records the mask source, background color and shares. protect: (x, y, radius) circles in
    normalized coordinates that are never treated as effects (eyes, mouth)."""
    from directions import effects
    info = dict(background='kept' if keep_background else None, effects='kept' if keep_effects else None)
    W, H = work
    px = np.asarray(im.convert('RGB').resize(work, Image.Resampling.LANCZOS), np.float32) / 255
    P = None
    if not (keep_background and keep_effects):
        # Body-part map (parts.py). On the nine labelled benchmark portraits: ToonOut kept 99.3 % of the
        # character but lost shaded's black sleeve (union 99.9 %), and the colour rule flagged 38 % of
        # energy's and 61 % of wide's visible skin (56 % of wide's mouth) as fire; gated by the map,
        # 15 % / 13 % / 0 %, with 89-92 % of the real fire still found.
        try:
            import parts
            if parts.available():
                P = parts.probabilities(im, work)
                info['parts'] = parts.MODEL
        except Exception as e:  # a missing or broken model must not stop a card
            info['parts'] = 'unavailable: ' + str(e)[:120]
    if keep_effects:
        E = np.zeros((H, W), np.float32)
    else:
        E = np.asarray(Image.fromarray(effects(im)[1]).resize(work, Image.Resampling.BILINEAR), np.float32)
        E = np.clip(E, 0, 1)
        if P is not None:
            E *= np.clip(P[0] + P[8], 0, 1)  # effects only where the map sees background or effects
        yy, xx = np.mgrid[:H, :W]
        for x, y, r in protect:
            d = np.hypot((xx + .5) / W - x, ((yy + .5) / H - y) * H / W)
            E *= np.clip((d / max(r, 1e-3) - 1) * 3, 0, 1)
    M = None
    if not keep_background:
        M, how = find(im, center)
        info['mask'] = how
        if M is None:
            info['background'] = 'kept: ' + how
        else:
            M = np.asarray(Image.fromarray(M).resize(work, Image.Resampling.BILINEAR), np.float32)
            if P is not None:
                M = np.maximum(M, np.clip(1 - P[0] - P[8], 0, 1))  # keep what either model calls character
    if M is None:
        if keep_effects or float(E.mean()) < .002:
            return dict(info=info, M=None, E=E, R=None, bg=None, color=None, painted=None, P=P)
        # Without a character mask, paint effects over with their non-effect surroundings.
        core = (1 - E) ** 4
        out = px * (1 - E[..., None]) + _fill(px, core) * E[..., None]
        info.update(effects_pct=round(float(E.mean() * 100), 2))
        return dict(info=info, M=None, E=E, R=None, bg=None, color=_fill(px, core), painted=E, P=P)
    core = M * (1 - E) ** 4
    color = _fill(px, core)
    # Effects inside the character are painted with character colors (fire on the chest becomes skin).
    # Effect pixels connected to the real background within a short reach (flame tips sticking out of
    # hair or shoulders) become background. A support-based rule turned a large chest fire into background.
    reach = (M < .5).astype(np.float32)
    flame = E > .35
    for _ in range(max(4, W // 20)):
        grown = reach.copy()
        grown[1:] = np.maximum(grown[1:], reach[:-1]); grown[:-1] = np.maximum(grown[:-1], reach[1:])
        grown[:, 1:] = np.maximum(grown[:, 1:], reach[:, :-1]); grown[:, :-1] = np.maximum(grown[:, :-1], reach[:, 1:])
        reach = np.where(flame, grown, reach)
    outward = _blur(reach * flame, 1.2)
    R = np.clip(M * (1 - E * outward), 0, 1)
    body = px * (1 - E[..., None]) + color * E[..., None]
    v2 = os.environ.get('E7_BG') == '2'
    scene_px = px[(M < .15) & (E < .3)]
    if v2:
        # Perceptual colour families of confident background, border weighted (scene_color).
        scene, info['scene'] = scene_color(px, M, E, P)
    elif len(scene_px) > 50:
        # Dominant color, not the median of a gradient: the most common coarse color bin, then its mean.
        q = np.floor(scene_px * 6).astype(int)
        key = q[:, 0] * 36 + q[:, 1] * 6 + q[:, 2]
        scene = scene_px[key == np.bincount(key).argmax()].mean(0)
    else:
        scene = np.array([.92, .91, .91])
    edge = (R > .5) & (_blur(R, 2) < .85)
    ring = np.median(px[edge], 0) if edge.sum() > 20 else body.reshape(-1, 3).mean(0)
    if palette is None:
        from fit import RGB as palette
    pair = None
    if v2:
        # The scene colour itself, full opacity when the palette has it (scene_backdrop). The outline
        # separation below turned pikachu's black backdrop dark grey and manga-scarf's white page pink.
        mix, bg, info['backdrop'] = scene_backdrop(scene, np.asarray(palette, np.float32))
        layer_color, opacity = mix[0] if mix else (GROUND, 0.)
        if len(mix) > 1:
            pair = [(np.asarray(c, np.float32), o) for c, o in mix]
            info['background_mix'] = [['#%02x%02x%02x' % tuple(int(round(v * 255)) for v in c), o] for c, o in mix]
    else:
        layer_color, opacity, bg = pick_background(scene, ring, np.asarray(palette, np.float32))
    info.update(background='#%02x%02x%02x' % tuple(int(round(c * 255)) for c in layer_color), background_opacity=round(float(opacity), 2),
                character_pct=round(float(R.mean() * 100), 2), effects_pct=round(float((E * M).mean() * 100), 2))
    out = dict(info=info, M=M, E=E, R=R, bg=bg, bg_layer=(layer_color, opacity), color=color, painted=E * R, P=P)
    if v2:
        out['scene'] = scene  # the scene colour before the palette mix (flatten's scene option takes it)
        if pair:
            out['scene_layers'] = pair  # an opaque base plus a tint: scene_planes.base_layers draws both
    return out


def intended(im, a):
    """The picture the card should show: character over one color, effects painted over."""
    if a['color'] is None:
        return im
    return _compose(im, a['E'], a['color'], a['R'], a['bg'])


def _compose(im, E, color, R, bg):
    """Composite at the image's own resolution: masks and fill colors are smooth and come from the work
    size, every other pixel is the original. (Upsampling a work-size composite blurred the line art.)"""
    size = im.size
    def up(a):
        return np.asarray(Image.fromarray(np.float32(a)).resize(size, Image.Resampling.BILINEAR), np.float32)
    px = np.asarray(im.convert('RGB'), np.float32) / 255
    e = np.clip(up(E), 0, 1)[..., None]
    fill = np.stack([up(color[..., i]) for i in range(3)], -1)
    out = px * (1 - e) + fill * e
    if R is not None:
        r = np.clip(up(R), 0, 1)[..., None]
        out = out * r + np.asarray(bg, np.float32) * (1 - r)
    return Image.fromarray(np.uint8(np.clip(out, 0, 1) * 255 + .5))
