"""Experimental character-only backdrop. Use with E7_BG=2 and E7_SCENE=1.

A single colour may need two matching layers in the kit. Fit the hue from real
scene pixels first. Charge a second slot only for a visible colour difference.
"""
import numpy as np


def hex_rgb(rgb):
    return '#%02x%02x%02x' % tuple(np.rint(np.clip(rgb, 0, 1)*255).astype(int))


def choose(scene, current, palette):
    """Compare the normal canvas mix with a solid base plus an aligned tint."""
    from character import _lab
    target = _lab(scene)
    error = float(np.linalg.norm(_lab(current) - target))
    if error < 5.5:
        return None
    pal = np.asarray(palette, np.float32)
    a = np.arange(.01, 1., .01, dtype=np.float32)
    mixes = pal[:,None,None,:] + (pal[None,:,None,:] - pal[:,None,None,:]) * a[:,None]
    dist = np.linalg.norm(_lab(mixes)-target,axis=-1)
    i,j,k = np.unravel_index(dist.argmin(),dist.shape)
    # A deliberately darker or lighter backdrop can help separate the subject.
    # Require a substantial win before spending a second slot.
    if dist[i,j,k] + 3 >= error or i == j:
        return None
    return [(pal[i],1.),(pal[j],round(float(a[k]),2))], mixes[i,j,k]


def prepare(analysis, image):
    """Apply negative-space and colour corrections before making the fitting target."""
    from character import scene_color
    from fit import RGB
    if analysis.get('R') is None or analysis.get('M') is None:
        return
    from PIL import Image
    M,E,P = analysis['M'],analysis['E'],analysis.get('P')
    px = np.asarray(image.convert('RGB').resize(M.shape[::-1], Image.Resampling.LANCZOS),'f')/255
    info = analysis['info']
    scene = analysis.get('scene')
    if scene is None:
        scene,info['scene'] = scene_color(px,M,E,P)
    from sky_gaps import refine_mask
    clean = refine_mask(px,M,E,P,scene,glare=True)
    if clean.shape != M.shape or not np.isfinite(clean).all():
        raise ValueError('Bad scene mask')
    # Only reopen gaps. Preserve the existing treatment of effects crossing the silhouette.
    analysis['M'] = np.minimum(M,clean)
    r = analysis['R'] = np.minimum(analysis['R'],clean)
    analysis['painted'] = E * r
    info['reopened_pixels'] = int(np.count_nonzero((M>=.5)&(clean<.5)))
    info['character_pct'] = round(float(r.mean()*100),2)
    info['effects_pct'] = round(float(analysis['painted'].mean()*100),2)
    analysis['scene'] = scene
    if (r<.2).mean() > .007:
        pair = choose(scene,analysis['bg'],RGB)
        if pair:
            analysis['scene_layers'],analysis['bg'] = pair
            info['background_mix'] = [[hex_rgb(c),a] for c,a in pair[0]]
            info['background'],info['background_opacity'] = info['background_mix'][0]
    info['scene_displayed'] = hex_rgb(analysis['bg'])
    analysis['uniform_scene'] = True


def base_layers(a):
    from reallocate import backdrop
    if a.get('R') is None:
        return []
    if a.get('scene_layers'):
        return [dict(type='square',x=.5,y=.5,width=1.04,height=1.04,rotation=0.,
                     color=hex_rgb(c),opacity=alpha) for c,alpha in a['scene_layers']]
    layer = backdrop(a.get('bg_layer'))
    return [layer] if layer else []


def coverage(layers, a):
    """Check the rendered sky including negative spaces, ignoring antialiased edge pixels."""
    from common import native
    from PIL import Image,ImageFilter
    if a.get('R') is None:
        return None
    core = np.asarray(Image.fromarray(np.uint8(a['R']<.1)).filter(ImageFilter.MinFilter(7))) > 0
    if core.sum() < 30:
        return None
    rgb = np.asarray(native(layers, core.shape[::-1]), np.float32)
    d = abs(rgb[core]-np.asarray(a['bg'])*255).max(axis=-1)
    return dict(pixels=int(len(d)),within_12_pct=round(float((d<=12).mean()*100),2),
                mean_max_error=round(float(d.mean()),2),p90=round(float(np.percentile(d,90)),2))

