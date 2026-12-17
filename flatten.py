"""Clean target (milestone M2): turn an anime frame into a flat cel-shaded illustration first.

    flatten(im, P=None, **options) -> PIL.Image (same size, RGB)
    flatten_layers(im, P=None, **options) -> dict(image, lines, tones, palette, tone_part, ...)

Why: the card optimizer copies every soft gradient, glow and blur of an anime frame with stacks of
translucent shapes, so the cards look ghostly. A flat, cleanly drawn input gives a clean card. This
does what a human card maker does first: solid colour planes per body part (a few tones each: base,
shadow, highlight), crisp dark line art, eyes and mouth kept close to the original.

P is the body-part probability map (9, H, W) from parts.py (any size; resized here). Without it the
image is treated as one part and eyes get no special care.

Steps (numpy + Pillow only):
 1. Line art: thin dark strokes = black top-hat of the luminance, thresholded at half the local
    stroke contrast (keeps the drawn width), hysteresis from line-like seeds.
 2. Colour layer at half size: lines filled in from their sides, edge-preserving smoothing, SLIC
    superpixels, then greedy merging within each body part. The merge cost is the colour contrast
    measured a few pixels across each shared boundary, so soft gradients and glows merge while crisp
    cel-shadow and highlight edges stay. Tiny regions fold into their most similar neighbour.
 3. Tones: the merged regions of each part are clustered into its few tones (adaptive k-means,
    area-weighted, in Lab); each tone gets the median colour of its pixels.
 4. Full size: tone boundaries re-placed on the smoothed image near each boundary (soft-gradient
    splits become smooth curves, not superpixel staircases), mode-filtered; the background becomes
    ONE flat scene colour (outline.rim; "one colour taken from the scene"); eyes and mouth
    re-quantized finely at pixel level (chroma-weighted, so iris colour survives); the lines drawn on
    top in a few flat line colours.

Every region is an exact RGB value (no dithering, no anti-aliasing), so common.flat_art passes
(0.75-0.89 of vertical pairs identical on the 15 test portraits; the human Yoruichi card is 0.81).
About 3.5-4.5 s at 840x1240 with P given (+1.6 s for the part map when P is None).
"""
import heapq
import math
import time
import numpy as np
from PIL import Image, ImageFilter

CLASSES = ('background', 'hair', 'face', 'eyes', 'mouth', 'skin', 'clothing', 'accessory', 'effects')
BG, HAIR, FACE, EYES, MOUTH, SKIN, CLOTH, ACC, FX = range(9)

# Per part: merge threshold (contrast in Lab units across a boundary that still merges), tone tolerance
# (mean Lab error allowed when clustering a part's regions into tones) and maximum number of tones.
MERGE = (16., 10., 11., 5., 6., 11., 10., 9., 14.)
TONE_TOL = (9., 7., 6., 4., 5., 6., 7., 7., 9.)
MAX_TONES = (4, 4, 3, 8, 4, 3, 6, 6, 4)

DEFAULTS = dict(
    work=0.5,            # segmentation grid scale (0.5 = half size)
    superpixels=4000,    # SLIC superpixels on the work grid
    compactness=6.,      # SLIC compactness (Lab units per superpixel spacing)
    slic_iters=6,
    smooth=2,            # bilateral smoothing iterations on the work grid
    across=2,            # boundary contrast measured this many work pixels to each side
    gradient=0.45,       # weight of the region-mean difference in the merge cost (caps chaining)
    merge_scale=1.0,     # multiplies every part's merge threshold
    tone_scale=1.0,      # multiplies every part's tone tolerance
    min_area=60,         # regions smaller than this (work pixels) fold into a neighbour
    cross_part=0.45,     # share of the merge threshold under which neighbours merge across part labels
    refine=3,            # tone boundaries re-placed within this many work pixels on the smoothed image
    line_kernel=7,       # top-hat window (full-size pixels): strokes up to ~kernel-2 wide are lines
    line_low=22,         # weakest stroke contrast kept (0-255 luminance)
    line_high=48,        # stroke contrast that seeds a line
    line_rel=0.5,        # threshold at this share of the local stroke contrast (keeps the width)
    line_coarse=0.8,     # weight of the half-size stroke response (soft strokes of upscaled frames)
    line_colors=6,       # flat line colours
    lines=True,
    eye_tones=10,        # pixel-level tones inside the eyes zone
    mouth_tones=5,
    detail_zone=0.45,    # eyes/mouth probability that starts the pixel-level zone
    detail_snap=9.,      # eye/mouth tones this close (Lab) to the colour layer's tone defer to it
    one_background=True, # the whole background in one flat scene colour (outline.rim, user's rule)
    background_sure=0.55,  # background tones at least this sure (mean P_bg) join the scene colour
    background_close=14.,  # ... and so do less sure ones within this Lab distance of it
    background_alike=8.,   # background tones this close to a character tone are left alone
    border_scene=False,  # every background-tone area connected to the card border becomes the scene
                         # colour too (glare, a dark corner, water); enclosed areas keep the protection
    scene=None,          # border_scene's colour (RGB 0..1 or 0..255), e.g. character.analyse(...)['scene']
                         # with E7_BG=2; None = character.scene_color on the part map alone
    mode=5,              # final mode filter on the tone map (odd, 0 = off)
)


# ----------------------------------------------------------------------------------- colour

_M = np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]], np.float32)
_WHITE = np.array([.9505, 1., 1.089], np.float32)


def rgb2lab(rgb):
    """sRGB in 0..1 (..., 3) -> CIE Lab."""
    x = np.where(rgb > .04045, ((rgb + .055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = (x @ _M.T) / _WHITE
    f = np.where(xyz > .008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1).astype(np.float32)


def lab2rgb(lab):
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    xyz = np.where(f > .206893, f ** 3, (f - 16 / 116) / 7.787) * _WHITE
    x = np.clip(xyz @ np.linalg.inv(_M).T, 0, 1)
    return np.where(x > .0031308, 1.055 * x ** (1 / 2.4) - .055, 12.92 * x).astype(np.float32)


# ----------------------------------------------------------------------------------- helpers

def _pil(a):
    return Image.fromarray(np.ascontiguousarray(a))


def _resize_f(a, size, resample=Image.Resampling.BILINEAR):
    """Resize a float 2-D array to size (W, H)."""
    return np.asarray(Image.fromarray(np.ascontiguousarray(a, np.float32), 'F').resize(size, resample), np.float32)


def _shift(a, dy, dx):
    """a shifted by (dy, dx) with edge replication: out[y, x] = a[y + dy, x + dx]."""
    h, w = a.shape[:2]
    ys = np.clip(np.arange(h) + dy, 0, h - 1)
    xs = np.clip(np.arange(w) + dx, 0, w - 1)
    return a[ys][:, xs]


def _dilate(mask, size):
    if size <= 1:
        return mask
    return np.asarray(_pil(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(size))) > 0


def _box_mean(mask, radius):
    return np.asarray(_pil(mask.astype(np.uint8) * 255).filter(ImageFilter.BoxBlur(radius)), np.float32) / 255


def _border_connected(mask):
    """Pixels of mask (bool H x W) 4-connected to the image border through mask pixels: alternating
    downward/upward row sweeps that spread along each row's runs, until nothing changes."""
    H, W = mask.shape
    reach = np.zeros_like(mask)
    reach[0], reach[-1], reach[:, 0], reach[:, -1] = mask[0], mask[-1], mask[:, 0], mask[:, -1]
    starts = np.concatenate([mask[:, :1], mask[:, 1:] & ~mask[:, :-1]], 1)
    run = np.cumsum(starts, 1) * mask            # run id per row (0 = not in mask)
    n = int(run.max()) + 1
    total = -1
    while int(reach.sum()) != total:
        total = int(reach.sum())
        for rows in (range(1, H), range(H - 2, -1, -1)):
            step = -1 if rows.step == 1 else 1
            for y in rows:
                cur = reach[y] | (reach[y + step] & mask[y])
                if cur.any():
                    hit = np.zeros(n, bool)
                    hit[run[y][cur]] = True
                    hit[0] = False
                    cur = hit[run[y]]
                reach[y] = cur
    return reach


# ----------------------------------------------------------------------------------- 1. lines

def line_art(gray, char=None, kernel=7, low=22, high=48, rel=.5, coarse=.8):
    """Thin dark strokes: bool mask (H, W) at full size. gray: PIL 'L'.

    Black top-hat at full size (strokes up to ~kernel px) and at half size (twice as wide: soft
    strokes of upscaled frames), the coarse one damped so it never widens a thin line."""
    close = gray.filter(ImageFilter.MaxFilter(kernel)).filter(ImageFilter.MinFilter(kernel))
    T = np.asarray(close, np.float32) - np.asarray(gray, np.float32)
    if coarse:
        half = gray.reduce(2)
        hc = half.filter(ImageFilter.MaxFilter(kernel)).filter(ImageFilter.MinFilter(kernel))
        Th = np.asarray(hc, np.float32) - np.asarray(half, np.float32)
        T = np.maximum(T, coarse * _resize_f(Th, gray.size))
    T8 = np.clip(T, 0, 255).astype(np.uint8)
    peak = np.asarray(_pil(T8).filter(ImageFilter.MaxFilter(5)), np.float32)
    weak = (T >= low) & (T >= rel * peak)
    # Seeds must be strong and line-like (not an isolated speck of noise or texture).
    seed = weak & (T >= high) & (_box_mean(weak, 3) >= 8 / 49)
    if char is not None:
        # Off the character (background, fire, glow) only very strong strokes seed a line.
        seed &= (char > .5) | (T >= 2 * high)
    grow = seed
    for _ in range(12):
        nxt = _dilate(grow, 5) & weak
        if np.array_equal(nxt, grow):
            break
        grow = nxt
    return grow, T


def line_colours(rgb8, gray8, mask, k):
    """Flat line colours: each stroke pixel takes its darkest 3x3 neighbour's colour, then k-means."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((0, 3), np.uint8)
    h, w = mask.shape
    best = np.full(ys.size, 999, np.int16)
    col = np.zeros((ys.size, 3), np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy, xx = np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)
            g = gray8[yy, xx].astype(np.int16)
            better = g < best
            best[better] = g[better]
            col[better] = rgb8[yy[better], xx[better]]
    lab = rgb2lab(col.astype(np.float32) / 255)
    cent, assign = kmeans(lab, np.ones(len(lab), np.float32), k, tol=4., seed_heaviest=False)
    out = np.zeros((len(cent), 3), np.float32)
    for j in range(len(cent)):
        out[j] = np.median(col[assign == j], 0)
    return np.round(out).astype(np.uint8)[assign]


# ----------------------------------------------------------------------------------- 2. regions

def fill_holes(img, hole, iters=8):
    """Replace hole pixels by the mean of known 4-neighbours, growing inwards."""
    out = img.copy()
    known = ~hole
    for _ in range(iters):
        if known.all():
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(known.shape, np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            k = _shift(known, dy, dx)
            acc += _shift(out, dy, dx) * k[..., None]
            cnt += k
        new = ~known & (cnt > 0)
        out[new] = acc[new] / cnt[new][:, None]
        known = known | new
    return out


def bilateral(lab, iters=2, sr=7., ss=1.2):
    """3x3 bilateral smoothing in Lab: removes grain, keeps edges."""
    for _ in range(iters):
        acc = np.zeros_like(lab)
        wsum = np.zeros(lab.shape[:2], np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nb = _shift(lab, dy, dx)
                d2 = ((nb - lab) ** 2).sum(-1)
                wgt = np.exp(-d2 / (2 * sr * sr) - (dy * dy + dx * dx) / (2 * ss * ss)).astype(np.float32)
                acc += nb * wgt[..., None]
                wsum += wgt
        lab = acc / wsum[..., None]
    return lab


def slic(lab, n=2600, m=9., iters=6):
    """SLIC superpixels (Achanta et al.), vectorized: each pixel compares the 9 nearest grid centres."""
    h, w = lab.shape[:2]
    S = max(4., float(np.sqrt(h * w / n)))
    ny, nx = max(1, int(round(h / S))), max(1, int(round(w / S)))
    sy, sx = h / ny, w / nx
    cy = (np.arange(ny) + .5) * sy
    cx = (np.arange(nx) + .5) * sx
    CY, CX = np.meshgrid(cy, cx, indexing='ij')
    CY, CX = CY.ravel().astype(np.float32), CX.ravel().astype(np.float32)
    C = lab[CY.astype(int), CX.astype(int)].astype(np.float32)
    K = ny * nx
    yy, xx = np.mgrid[0:h, 0:w]
    gy = np.minimum((yy / sy).astype(np.int32), ny - 1).ravel()
    gx = np.minimum((xx / sx).astype(np.int32), nx - 1).ravel()
    yf, xf = yy.ravel().astype(np.float32), xx.ravel().astype(np.float32)
    L = lab.reshape(-1, 3)
    cand = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cand.append((np.clip(gy + dy, 0, ny - 1) * nx + np.clip(gx + dx, 0, nx - 1)).astype(np.int32))
    wsp = np.float32(m * m / (S * S))
    label = cand[4].copy()
    for _ in range(iters):
        best = np.full(h * w, np.inf, np.float32)
        for k in cand:
            d = ((L - C[k]) ** 2).sum(1) + ((yf - CY[k]) ** 2 + (xf - CX[k]) ** 2) * wsp
            better = d < best
            best[better] = d[better]
            label[better] = k[better]
        cnt = np.bincount(label, minlength=K).astype(np.float32)
        ok = cnt > 0
        for j in range(3):
            s = np.bincount(label, weights=L[:, j], minlength=K)
            C[ok, j] = s[ok] / cnt[ok]
        CY[ok] = np.bincount(label, weights=yf, minlength=K)[ok] / cnt[ok]
        CX[ok] = np.bincount(label, weights=xf, minlength=K)[ok] / cnt[ok]
    _, label = np.unique(label, return_inverse=True)
    return label.reshape(h, w).astype(np.int32)


def boundary_stats(label, lab, d):
    """Adjacent region pairs with boundary length and summed contrast measured d pixels across."""
    h, w = label.shape
    K = int(label.max()) + 1
    keys, contr = [], []
    # horizontal neighbours (y, x) | (y, x + 1)
    a, b = label[:, :-1], label[:, 1:]
    m = a != b
    xl = np.clip(np.arange(w - 1) - d, 0, w - 1)
    xr = np.clip(np.arange(1, w) + d, 0, w - 1)
    c = np.sqrt(((lab[:, xl] - lab[:, xr]) ** 2).sum(-1))
    keys.append(np.minimum(a, b)[m].astype(np.int64) * K + np.maximum(a, b)[m]); contr.append(c[m])
    # vertical neighbours
    a, b = label[:-1], label[1:]
    m = a != b
    yt = np.clip(np.arange(h - 1) - d, 0, h - 1)
    yb = np.clip(np.arange(1, h) + d, 0, h - 1)
    c = np.sqrt(((lab[yt] - lab[yb]) ** 2).sum(-1))
    keys.append(np.minimum(a, b)[m].astype(np.int64) * K + np.maximum(a, b)[m]); contr.append(c[m])
    keys = np.concatenate(keys); contr = np.concatenate(contr).astype(np.float64)
    uk, inv = np.unique(keys, return_inverse=True)
    cnt = np.bincount(inv)
    csum = np.bincount(inv, weights=contr)
    return (uk // K).astype(np.int64), (uk % K).astype(np.int64), cnt, csum


def merge_regions(label, lab, P, opt):
    """Greedy region merging (lowest cost first) within body parts. Returns the merged label map
    and the part of each merged region."""
    h, w = label.shape
    K = int(label.max()) + 1
    flat = label.ravel()
    area = np.bincount(flat, minlength=K).astype(np.float64)
    lsum = np.stack([np.bincount(flat, weights=lab[..., j].ravel(), minlength=K) for j in range(3)], 1)
    psum = np.stack([np.bincount(flat, weights=P[j].ravel(), minlength=K) for j in range(P.shape[0])], 1)
    part = psum.argmax(1)
    u, v, cnt, csum = boundary_stats(label, lab, opt['across'])
    tau = np.array(MERGE, np.float64) * opt['merge_scale']
    if P.shape[0] != 9:
        tau = np.full(P.shape[0], 10. * opt['merge_scale'])
    kappa = opt['gradient']
    amin = float(opt['min_area'])
    adj = [dict() for _ in range(K)]
    for a, b, n_, s_ in zip(u.tolist(), v.tolist(), cnt.tolist(), csum.tolist()):
        e = [n_, s_]
        adj[a][b] = e
        adj[b][a] = e
    stamp = [0] * K
    alive = [True] * K
    parent = list(range(K))
    mean = (lsum / area[:, None]).tolist()
    area = area.tolist()
    part = part.tolist()
    tau = tau.tolist()
    detail = {EYES, MOUTH} if P.shape[0] == 9 else set()
    cross = opt['cross_part']

    def cost(a, b):
        n_, s_ = adj[a][b]
        bc = s_ / n_
        ma, mb = mean[a], mean[b]
        dc = math.sqrt((ma[0] - mb[0]) ** 2 + (ma[1] - mb[1]) ** 2 + (ma[2] - mb[2]) ** 2)
        c = max(bc, kappa * dc)
        pa, pb = part[a], part[b]
        small = min(area[a], area[b])
        t = min(tau[pa], tau[pb])
        if pa != pb:
            if small < amin:
                c *= 1.5
            elif pa in detail or pb in detail:
                return math.inf
            else:
                # the part map must not split one homogeneous colour area: near-identical neighbours
                # with no edge between them merge whatever their labels
                return max(bc, dc) / (cross * t)
        if small < amin:
            c *= (small / amin) ** .5
            # tiny fragments also look at how much boundary they share
            c *= 1.25 - .5 * min(1., n_ / (2 * math.sqrt(small) + 1))
        return c / t

    heap = []
    for a in range(K):
        for b in adj[a]:
            if a < b:
                heap.append((cost(a, b), a, b, 0, 0))
    heapq.heapify(heap)
    while heap:
        c, a, b, sa, sb = heapq.heappop(heap)
        if c >= 1:
            break
        if not (alive[a] and alive[b]) or stamp[a] != sa or stamp[b] != sb:
            continue
        # merge the smaller into the larger
        if area[a] > area[b]:
            a, b = b, a
        area[b] += area[a]; lsum[b] += lsum[a]; psum[b] += psum[a]
        mean[b] = (lsum[b] / area[b]).tolist()
        part[b] = int(psum[b].argmax())
        del adj[b][a]
        for n_, e in adj[a].items():
            if n_ == b:
                continue
            del adj[n_][a]
            if n_ in adj[b]:
                e2 = adj[b][n_]
                e2[0] += e[0]; e2[1] += e[1]
            else:
                adj[b][n_] = e
                adj[n_][b] = e
        adj[a] = {}
        alive[a] = False
        parent[a] = b
        stamp[b] += 1
        for n_ in adj[b]:
            cc = cost(b, n_)
            if cc < 1:
                x, y = (b, n_) if b < n_ else (n_, b)
                heapq.heappush(heap, (cc, x, y, stamp[x], stamp[y]))
    # resolve parents
    root = np.arange(K)
    par = np.array(parent)
    while True:
        nxt = par[par]
        if np.array_equal(nxt, par):
            break
        par = nxt
    _, ids = np.unique(par, return_inverse=True)
    merged = ids[label]
    # part of each merged region from its summed probabilities
    flat = merged.ravel()
    R = int(merged.max()) + 1
    ps = np.stack([np.bincount(flat, weights=P[j].ravel(), minlength=R) for j in range(P.shape[0])], 1)
    return merged, ps.argmax(1)


# ----------------------------------------------------------------------------------- 3. tones

def kmeans(x, wts, kmax, tol, iters=12, seed_heaviest=True):
    """Adaptive weighted k-means: the smallest k (<= kmax) whose weighted mean error is below tol
    and whose heavier points all lie within 2.5 tol of their centre. Deterministic."""
    x = np.asarray(x, np.float32)
    wts = np.asarray(wts, np.float64)
    if len(x) > 6000:
        # fit on an even subsample, assign everything
        step = int(np.ceil(len(x) / 6000))
        cent, _ = kmeans(x[::step], wts[::step], kmax, tol, iters, seed_heaviest)
        d = ((x[:, None] - cent[None]) ** 2).sum(-1)
        assign = d.argmin(1)
        used = np.unique(assign)
        remap = np.zeros(len(cent), np.int64)
        remap[used] = np.arange(len(used))
        return cent[used], remap[assign]
    n = len(x)
    if n == 0:
        return np.zeros((0, x.shape[1]), np.float32), np.zeros(0, np.int64)
    heavy = wts >= wts.sum() * .002
    cent = np.array([x[int(wts.argmax())] if seed_heaviest else (x * wts[:, None]).sum(0) / wts.sum()], np.float32)
    best = None
    for k in range(1, kmax + 1):
        if k > 1:
            d = ((x[:, None] - cent[None]) ** 2).sum(-1).min(1)
            cent = np.vstack([cent, x[int((d * wts).argmax())]])
        for _ in range(iters):
            d = ((x[:, None] - cent[None]) ** 2).sum(-1)
            assign = d.argmin(1)
            new = cent.copy()
            for j in range(len(cent)):
                s = assign == j
                if s.any():
                    new[j] = (x[s] * wts[s, None]).sum(0) / wts[s].sum()
            if np.allclose(new, cent, atol=.05):
                cent = new
                break
            cent = new
        d = np.sqrt(((x[:, None] - cent[None]) ** 2).sum(-1))
        assign = d.argmin(1)
        e = d[np.arange(n), assign]
        best = (cent.copy(), assign)
        if (e * wts).sum() / wts.sum() < tol and (not heavy.any() or e[heavy].max() < 2.5 * tol):
            break
        if k >= n:
            break
    cent, assign = best
    used = np.unique(assign)
    remap = np.zeros(len(cent), np.int64)
    remap[used] = np.arange(len(used))
    return cent[used], remap[assign]


# ----------------------------------------------------------------------------------- main

def flatten(im, P=None, **options):
    """Flat cel-shaded version of im (PIL image), same size, RGB."""
    return flatten_layers(im, P, **options)['image']


def flatten_layers(im, P=None, **options):
    opt = dict(DEFAULTS)
    unknown = set(options) - set(opt)
    if unknown:
        raise TypeError(f'unknown flatten options: {sorted(unknown)}')
    opt.update(options)
    times = {}
    t0 = time.perf_counter()
    im = im.convert('RGB')
    W, H = im.size
    ww, wh = max(8, int(round(W * opt['work']))), max(8, int(round(H * opt['work'])))
    if P is None:
        try:
            import parts
            P = parts.probabilities(im, (ww, wh)) if parts.available() else None
        except Exception:
            P = None
        times['parts'] = time.perf_counter() - t0
    if P is None:
        Pw = np.ones((1, wh, ww), np.float32)
    else:
        P = np.asarray(P, np.float32)
        Pw = P if P.shape[1:] == (wh, ww) else np.stack([_resize_f(c, (ww, wh)) for c in P])
    nparts = Pw.shape[0]
    t = time.perf_counter()

    rgb8 = np.asarray(im)
    gray = im.convert('L')
    gray8 = np.asarray(gray)
    rgb = rgb8.astype(np.float32) / 255

    # 1. line art at full size
    char = None
    if nparts == 9:
        char = np.clip(1 - _resize_f(Pw[BG] + Pw[FX], (W, H)), 0, 1)
    if opt['lines']:
        lines, _ = line_art(gray, char, opt['line_kernel'], opt['line_low'], opt['line_high'], opt['line_rel'],
                            opt['line_coarse'])
    else:
        lines = np.zeros((H, W), bool)
    times['lines'] = time.perf_counter() - t; t = time.perf_counter()

    # 2. colour layer on the work grid: lines filled in from their sides, smoothed, superpixels, merged
    keep = (~lines).astype(np.float32)
    kw = _resize_f(keep, (ww, wh), Image.Resampling.BOX)
    small = np.stack([_resize_f(rgb[..., j] * keep, (ww, wh), Image.Resampling.BOX) for j in range(3)], -1)
    hole = kw < .05
    small = small / np.maximum(kw, 1e-3)[..., None]
    small = fill_holes(small, hole)
    lab = bilateral(rgb2lab(np.clip(small, 0, 1)), opt['smooth'])
    times['prep'] = time.perf_counter() - t; t = time.perf_counter()
    sp = slic(lab, opt['superpixels'], opt['compactness'], opt['slic_iters'])
    times['slic'] = time.perf_counter() - t; t = time.perf_counter()
    region, rpart = merge_regions(sp, lab, Pw, opt)
    times['merge'] = time.perf_counter() - t; t = time.perf_counter()

    # 3. tones per part
    R = int(region.max()) + 1
    flat = region.ravel()
    area = np.bincount(flat, minlength=R).astype(np.float64)
    rmean = np.stack([np.bincount(flat, weights=lab[..., j].ravel(), minlength=R) for j in range(3)], 1) / np.maximum(area, 1)[:, None]
    tone_of = np.zeros(R, np.int64)
    tone_part = []
    tone_lab = []
    for p in range(nparts):
        idx = np.nonzero(rpart == p)[0]
        if idx.size == 0:
            continue
        if nparts == 9:
            kmax, tol = MAX_TONES[p], TONE_TOL[p] * opt['tone_scale']
        else:
            kmax, tol = 12, 7. * opt['tone_scale']
        cent, assign = kmeans(rmean[idx], area[idx], kmax, tol)
        tone_of[idx] = len(tone_part) + assign
        tone_part += [p] * len(cent)
        tone_lab.append(cent)
    tone_part = np.array(tone_part)
    ntones = len(tone_part)
    tmap = tone_of[region]                       # work grid tone index
    # tone colour = median colour of its pixels (line-free work image)
    pal = np.zeros((ntones, 3), np.float32)
    tf = tmap.ravel()
    order = np.argsort(tf, kind='stable')
    bounds = np.searchsorted(tf[order], np.arange(ntones + 1))
    sm = small.reshape(-1, 3)[order]
    for j in range(ntones):
        seg = sm[bounds[j]:bounds[j + 1]]
        pal[j] = np.median(seg, 0) if len(seg) else lab2rgb(tone_lab[0][:1])[0]
    times['tones'] = time.perf_counter() - t; t = time.perf_counter()

    # 4. full size: refine boundaries to the pixel colours, mode filter
    if ntones > 255:
        raise RuntimeError('too many tones')
    t8 = tmap.astype(np.uint8)
    r = max(1, int(opt['refine']))
    offs = [(0, 0)] + [(dy * r, dx * r) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    up = [np.asarray(_pil(_shift(t8, dy, dx)).resize((W, H), Image.Resampling.NEAREST)) for dy, dx in offs]
    base = up[0]
    border = np.zeros((H, W), bool)
    for u_ in up[1:]:
        border |= u_ != base
    full = base.copy()
    if border.any():
        # Near a tone boundary each pixel takes the closest of the nearby tones, judged on the smoothed
        # line-free image: crisp edges stay where they are, splits of a soft gradient become smooth
        # curves instead of superpixel staircases.
        ys, xs = np.nonzero(border)
        sm_full = np.stack([_resize_f(small[..., j], (W, H)) for j in range(3)], -1)
        px = rgb2lab(np.clip(sm_full[ys, xs], 0, 1))
        pal_lab = rgb2lab(pal)
        bestd = ((px - pal_lab[base[ys, xs]]) ** 2).sum(1) * .7   # bias towards the grid's own tone
        bestt = base[ys, xs].copy()
        for u_ in up[1:]:
            tt = u_[ys, xs]
            d = ((px - pal_lab[tt]) ** 2).sum(1)
            better = d < bestd
            bestd[better] = d[better]
            bestt[better] = tt[better]
        full[ys, xs] = bestt
    if opt['mode'] and opt['mode'] > 1:
        full = np.asarray(_pil(full).filter(ImageFilter.ModeFilter(opt['mode']))).copy()
    bg_tone = None
    if nparts == 9 and opt['one_background']:
        # One flat scene colour for the whole background: the background tone with the largest
        # area, chromatic tones preferred (a blue sky stays blue rather than its white clouds).
        # Judged on confident background pixels only: the part map sometimes gives big skin or hair
        # areas to the background, and those must neither set the colour nor be repainted.
        bg_t = np.nonzero(tone_part == BG)[0]
        if bg_t.size:
            pb = Pw[BG].astype(np.float64)
            # the scene is what surrounds the character: the card's outer band counts three times
            band = np.ones_like(pb)
            m = max(2, int(.08 * min(wh, ww)))
            band[:m] = band[-m:] = 3
            band[:, :m] = band[:, -m:] = 3
            tw = tmap.ravel()
            sure = np.bincount(tw, weights=(pb ** 4 * band).ravel(), minlength=ntones)[bg_t]
            conf = np.bincount(tw, weights=pb.ravel(), minlength=ntones)[bg_t] / np.maximum(1, np.bincount(tw, minlength=ntones)[bg_t])
            tl = rgb2lab(pal[bg_t])
            # A "background" tone matching a sizeable character tone is most likely a mislabelled
            # body part (shaded's skin): it neither votes nor gets repainted.
            area_t = np.bincount(tw, minlength=ntones)
            ch = np.nonzero(~np.isin(tone_part, (BG, FX)) & (area_t >= .005 * tw.size))[0]
            if ch.size:
                dch = np.sqrt(((tl[:, None] - rgb2lab(pal[ch])[None]) ** 2).sum(-1)).min(1)
            else:
                dch = np.full(len(bg_t), 99.)
            alike = dch < opt['background_alike']
            score = sure * (1 + np.hypot(tl[:, 1], tl[:, 2]) / 50) * np.where(alike, .05, 1)
            k = int(score.argmax())
            if opt['border_scene']:
                # The scene colour by the user's rule (character.scene_color: colour families, a blue
                # sky stays blue, dark stays dark): the caller's when given (character.analyse with
                # E7_BG=2 also sees ToonOut, which keeps shaded's skin and energy's glow out), else the
                # same rule on the part map alone. The nearest background tone takes exactly that colour.
                sc = opt['scene']
                if sc is None:
                    from character import scene_color
                    sc = scene_color(np.clip(small, 0, 1), np.clip(1 - Pw[BG] - Pw[FX], 0, 1), Pw[FX], Pw)[0]
                sc = np.asarray(sc, np.float32).ravel()[:3]
                sc = sc / 255 if sc.max() > 1 else sc
                sl = rgb2lab(sc[None])[0]
                k = int(np.sqrt(((tl - sl) ** 2).sum(1)).argmin())
                pal[bg_t[k]] = sc
                tl[k] = sl
            bg_tone = int(bg_t[k])
            close = np.sqrt(((tl - tl[k]) ** 2).sum(1)) < opt['background_close']
            join = bg_t[((conf >= opt['background_sure']) & ~alike) | close]
            full[np.isin(full, join)] = bg_tone
            if opt['border_scene']:
                # Whatever background reaches the card's border is scene: a sun glare (effects tones
                # the map half calls background), a dark corner or water there take the scene colour.
                # Areas the character encloses are not reached and keep the protection above; so do
                # tones alike a character tone and far from the scene colour (shaded's mislabelled skin).
                fx_t = np.nonzero(tone_part == FX)[0]
                if fx_t.size:
                    pbf = np.bincount(tw, weights=pb.ravel(), minlength=ntones)[fx_t] / np.maximum(1, area_t[fx_t])
                    fx_t = fx_t[pbf >= .25]
                scene_t = np.r_[bg_t[~(alike & ~close)], fx_t]
                full[_border_connected(np.isin(full, scene_t))] = bg_tone
            if lines.any():
                # strokes in the scene away from the character go; the silhouette outline stays
                lines = lines & _dilate(full != bg_tone, 9)
    out = np.round(pal[full] * 255).astype(np.uint8)
    times['render'] = time.perf_counter() - t; t = time.perf_counter()

    # eyes and mouth: pixel-level tones in their zone, snapped to the surrounding tones where close
    detail = np.zeros((H, W), bool)
    if nparts == 9:
        for p, k in ((EYES, opt['eye_tones']), (MOUTH, opt['mouth_tones'])):
            zw = Pw[p] > opt['detail_zone']
            if zw.sum() < 8:
                continue
            # work on the zone's bounding box only
            yw, xw = np.nonzero(zw)
            fy, fx = H / wh, W / ww
            y0, y1 = max(0, int(yw.min() * fy) - 6), min(H, int((yw.max() + 1) * fy) + 6)
            x0, x1 = max(0, int(xw.min() * fx) - 6), min(W, int((xw.max() + 1) * fx) + 6)
            zb = np.asarray(_pil(zw.astype(np.uint8) * 255).resize((W, H), Image.Resampling.BILINEAR))[y0:y1, x0:x1] > 127
            zb = _dilate(zb, 3)
            z = np.zeros((H, W), bool)
            z[y0:y1, x0:x1] = zb
            ys, xs = np.nonzero(z)
            labz = rgb2lab(rgb[ys, xs])
            # chroma counts more than lightness here: iris colour carries identity
            cent, assign = kmeans(labz * np.float32([1., 1.6, 1.6]), np.ones(len(ys)), k, 3., iters=10)
            cent = cent / np.float32([1., 1.6, 1.6])
            # clusters close to the colour layer's own tone there are left to the colour layer
            own_lab = rgb2lab(pal[full[ys, xs]])
            cols = np.zeros((len(cent), 3), np.float32)
            for j in range(len(cent)):
                s = assign == j
                cols[j] = np.median(rgb[ys[s], xs[s]], 0)
            de = np.sqrt(((cent[assign] - own_lab) ** 2).sum(1))
            take = de > opt['detail_snap']
            idx8 = np.zeros((H, W), np.uint8)
            idx8[ys[take], xs[take]] = assign[take] + 1
            # tidy speckle inside the zone
            box = np.asarray(_pil(idx8[y0:y1, x0:x1]).filter(ImageFilter.ModeFilter(3)))
            sel = np.zeros((H, W), bool)
            sel[y0:y1, x0:x1] = zb & (box > 0)
            idx8[y0:y1, x0:x1] = box
            out[sel] = np.round(cols[idx8[sel] - 1] * 255).astype(np.uint8)
            detail |= sel
    times['detail'] = time.perf_counter() - t; t = time.perf_counter()

    # lines on top, in a few flat colours
    if lines.any():
        lc = line_colours(rgb8, gray8, lines, opt['line_colors'])
        out[lines] = lc
    times['line_colours'] = time.perf_counter() - t
    times['total'] = time.perf_counter() - t0
    return dict(image=Image.fromarray(out), lines=lines, tones=full, palette=np.round(pal * 255).astype(np.uint8),
                tone_part=tone_part, background_tone=bg_tone, work_regions=region, superpixels=sp,
                detail=detail, times=times)
