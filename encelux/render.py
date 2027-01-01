"""Render one view of a scene to pixels or vector shapes."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from matplotlib.colors import to_rgb
from scipy import ndimage as ndi

from .raster import corner_weights, rasterize, view_matrix
from .styles import lin2srgb, shade, srgb2lin


@dataclass
class Part:
    """Geometry plus what to paint on it."""
    v: np.ndarray
    f: np.ndarray
    n: np.ndarray
    ao: np.ndarray | None
    sulc: np.ndarray | None
    lab: np.ndarray            # region id per vertex (0 = none)
    scalar: np.ndarray | None  # vertex data (NaN = none) or None for region data
    wall: np.ndarray | None    # medial-wall mask
    tag: object = None


@dataclass
class Tile:
    """A rendered view and the exact region/value shown at every pixel."""
    parts: list
    M: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    hemi: str
    view: object
    rgba: np.ndarray = None
    labels: np.ndarray = None      # region id per final pixel (-1 background)
    px_per_mm: float = 1.
    extra: dict = field(default_factory=dict)

    @property
    def size_mm(self): return self.hi - self.lo


def project(parts, view, hemi, pad=1.0):
    M = view_matrix(view, hemi); P = np.concatenate([p.v @ M.T for p in parts])
    lo, hi = np.nanmin(P, 0)[:2] - pad, np.nanmax(P, 0)[:2] + pad
    return Tile(parts, M, lo, hi, hemi, view)


def merge(parts):
    off = np.cumsum([0] + [len(p.v) for p in parts]); g = lambda k, d: np.concatenate([getattr(p, k) if getattr(p, k) is not None else np.full(len(p.v), d) for p in parts])
    return Part(np.concatenate([p.v for p in parts]), np.concatenate([p.f + o for p, o in zip(parts, off)]), np.concatenate([p.n for p in parts]), g('ao', 1.), g('sulc', 0.) if any(p.sulc is not None for p in parts) else None,
                g('lab', 0), g('scalar', np.nan) if any(p.scalar is not None for p in parts) else None, g('wall', False))


_SH = {}


def soft_shadow(p, M, key, n=14, spread=.38):
    """Share of a large area light visible from each vertex."""
    k = np.asarray(key, float); k = k / np.linalg.norm(k); ck = (len(p.v), float(np.nansum(np.abs(p.v[::89]))), tuple(np.round(M.T @ k, 4)))
    if ck in _SH: return _SH[ck]
    a = np.cross(k, [0, 1, 0]); a /= np.linalg.norm(a); b = np.cross(k, a); i = np.arange(n) + .5; r = spread * np.sqrt(i / n); t = np.pi * (1 + 5 ** .5) * i
    D = (k + r[:, None] * (np.cos(t)[:, None] * a + np.sin(t)[:, None] * b)) @ M; D /= np.linalg.norm(D, axis=1, keepdims=True)
    v = np.nan_to_num(p.v); c = (v.min(0) + v.max(0)) / 2; R = np.linalg.norm(v - c, axis=1).max(); size = 800; s = size / (2.04 * R); acc = np.zeros(len(v))
    for d in D:
        up = np.array([0, 0, 1.]) if abs(d[2]) < .9 else np.array([0, 1., 0]); e = np.cross(up, d); e /= np.linalg.norm(e); Q = (v - c) @ np.stack([e, np.cross(d, e), d]).T
        g = rasterize(Q, p.f, size, size, s, (0, 0)); X, Y = Q[:, 0] * s + size / 2 - .5, size / 2 - .5 - Q[:, 1] * s
        z = ndi.maximum_filter(g.depth, 1)[np.clip(np.rint(Y), 0, size - 1).astype(int), np.clip(np.rint(X), 0, size - 1).astype(int)]
        slack = 1.2 + 1.6 * (1 - np.clip(p.n @ d, 0, 1))
        acc += np.clip(1 - (z - Q[:, 2] - slack) / 1.5, 0, 1)
    if len(_SH) > 24: _SH.clear()
    _SH[ck] = acc / n; return _SH[ck]


def pixel_values(g, scalar):
    """Interpolate vertex data; a pixel is empty when most of its weight is empty."""
    f = g.faces[g.face[g.mask]]; b = g.weights; x = scalar[f]; ok = np.isfinite(x); w = (b * ok).sum(1)
    return np.where(w > .5, (b * np.where(ok, x, 0)).sum(1) / np.maximum(w, 1e-9), np.nan)


_CW = {}


def label_weights(p):
    k = (hash(np.ascontiguousarray(p.f).tobytes()), hash(p.lab.tobytes()))        # the corner order matters, not only the number of triangles
    if k not in _CW:
        if len(_CW) > 12: _CW.clear()
        _CW[k] = corner_weights(p.f, p.lab)
    return _CW[k]


def clean_labels(L, min_px):
    """Label image for outlines: specks smaller than ``min_px`` take the surrounding label."""
    from .vector import despeckle
    Q = despeckle(L, min_px)
    return Q if Q is L else np.where(L >= 0, Q, -1)


def border_mask(L, a, b, width_px):
    """Anti-aliased lines wherever two regions meet, for image rows ``a`` to ``b`` of the label image (not yet limited to the visible surface)."""
    if width_px <= 0: return np.zeros((b - a, L.shape[1]))
    k = int(np.ceil(width_px / 2 + 2)); lo = max(a - k, 0); Q = L[lo:b + k]; H, W = Q.shape         # rows further away cannot reach this band
    ok = lambda p, q: (p != q) & (p >= 0) & (q >= 0); h = ok(Q[:, 1:], Q[:, :-1]); v = ok(Q[1:], Q[:-1])
    if not (h.any() or v.any()): return np.zeros((b - a, W))
    # distance to the crack itself, evaluated on a doubled grid
    E = np.ones((2 * H - 1, 2 * W - 1), bool); E[::2, 1::2] = ~h; E[1::2, ::2] = ~v
    d = ndi.distance_transform_edt(E)[::2, ::2][a - lo:b - lo] / 2
    return np.clip(width_px / 2 - d + .5, 0, 1)


BAND_PX = 1_000_000      # pixels shaded at once; sets peak memory, never the result


def shade_tile(t: Tile, px_per_mm, st, cmap_fn, lut, border_w, ss=2, sulc=None, alpha=1., bg_shell=None, border_only=None, highlight=None):
    """Fill ``t.rgba`` (premultiplied, final resolution) and ``t.labels``.

    Visibility and labels are found for the whole view, then pixels are shaded
    in horizontal bands so that memory stays small at any size.

    lut : (n+1, 4) colour per region id, row 0 = no region.
    highlight : (ids, width_px, colour) for an extra border around chosen regions.
    """
    W, H = (np.maximum(np.rint(t.size_mm * px_per_mm), 1)).astype(int); s = px_per_mm * ss; c = (t.lo + t.hi) / 2; p = merge(t.parts); t.px_per_mm = px_per_mm
    P = p.v @ t.M.T; passes = [False] if (alpha >= 1 and not (st['shell'] and st['shell'] < 1)) else [True, False]; flat = t.extra.get('flat')
    sh = soft_shadow(p, t.M, st['key_dir']) if st['soft_shadow'] else None; n_cam = p.n @ t.M.T; cw = label_weights(p); min_px = int(1.5 * s ** 2)
    step = max(1, BAND_PX // (W * ss * ss)) * ss; bands = [(a, min(a + step, H * ss)) for a in range(0, H * ss, step)]
    layers = []
    for far in passes:
        g = rasterize(P, p.f, W * ss, H * ss, s, c, cull=not flat, far=far); depth = g.depth[ss // 2::ss, ss // 2::ss].copy(); g.depth = None
        L = np.concatenate([g.rows(a, b).labels(p.lab, cw) for a, b in bands]); LB = LH = None
        if border_w > 0 and st['border_alpha']: LB = clean_labels(L, min_px)
        if highlight is not None and not far: LH = clean_labels(np.where(np.isin(L, highlight[0]), L, np.minimum(L, 0)).astype(np.int32), min_px)
        layers.append((far, g, L, LB, LH))
    out = np.empty((H, W, 4)); glow = np.zeros((H, W)) if st['glow'] and layers[-1][3] is not None else None
    for a, b in bands:
        r = slice(a // ss, b // ss); out[r], q = _shade_band(a, b, layers, t, p, n_cam, sh, st, cmap_fn, lut, border_w, ss, sulc, alpha, highlight, flat)
        if glow is not None: glow[r] = q
    if glow is not None:                       # bloom around borders
        r = t.extra['pt']; halo = (ndi.gaussian_filter(glow, 1.6 * r) * 1.1 + ndi.gaussian_filter(glow, 5 * r) * .9) * st['glow']
        gc = np.array(to_rgb(st['border_color'])); out[..., :3] = np.clip(1 - (1 - out[..., :3]) * (1 - .55 * np.clip(halo, 0, 1)[..., None] * gc * out[..., 3:]), 0, 1)
    t.rgba = out; t.labels = L[ss // 2::ss, ss // 2::ss].copy(); t.extra['depth'] = depth
    return t


def _shade_band(y0, y1, layers, t, p, n_cam, sh, st, cmap_fn, lut, border_w, ss, sulc, alpha, highlight, flat):
    """Shade supersampled rows ``y0`` to ``y1`` and average them to final pixels. Returns RGBA and the border coverage (for glow)."""
    acc = 0.; glow = None; w = layers[0][1].face.shape[1]
    for far, G, L_, LB, LH in layers:
        g = G.rows(y0, y1); m = g.mask; L = L_[y0:y1]; N = g.interp(n_cam)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        if far or flat: N = N * np.sign(N[:, 2:3] + 1e-12)
        ao = g.interp(p.ao) if p.ao is not None else np.ones(len(N)); col = lut[np.maximum(L[m], 0)].copy(); has = L[m] > 0
        if p.scalar is not None:
            x = pixel_values(g, p.scalar); has = np.isfinite(x); col[has] = cmap_fn(x[has]); col[~has] = lut[0]
        a = col[:, 3].copy(); wall = g.interp(p.wall.astype(float)) > .5
        blank = (~has) | (col[:, 3] <= 0); base = np.where(blank[:, None], np.where(wall[:, None], to_rgb(st['wall']), to_rgb(st['nan'])), col[:, :3])
        if p.sulc is not None and st['sulc'] and not st['unlit']:
            # the folding pattern is drawn at full strength on bare cortex and faintly under data, where it would change the colours
            q = np.where(blank, 1, st['data_sulc']) / (1 + np.exp(-g.interp(p.sulc) / (np.nanstd(p.sulc) * .22 + 1e-9))); k = st['sulc'] * (1 if sulc is None else sulc) * np.where(blank, 1, st['shading']); ao = ao * (1 - .55 * k * q)
            base = base * (1 - k * .62 * q)[:, None]
        em = None
        if st['glow']: em = srgb2lin(base) * (has & ~blank)[:, None] * .16 * st['glow']
        rgb = shade(base, N, ao, st, None if sh is None else g.interp(sh), em)
        op = np.full(len(rgb), float(alpha))
        if st['shell'] is not None:
            z = np.clip(N[:, 2], 0, 1); fres = st['shell'] + (1 - st['shell']) * (1 - z) ** 2.2; op = np.where(blank, fres * (.9 if not far else .5), np.where(far, .55, .97)) * alpha
            if st['wall_solid'] and not far: op = np.where(blank & wall, alpha, op)
        op = np.where(blank, op, op * np.where(a > 0, a, 1)); img = np.zeros((y1 - y0, w, 4))
        img[m, :3] = rgb; img[m, 3] = op
        if LB is not None:
            bm = border_mask(LB, y0, y1, border_w * ss) * m * st['border_alpha']; bc = np.array(to_rgb(st['border_color'])); img[..., :3] += bm[..., None] * (bc - img[..., :3]); img[..., 3] = np.maximum(img[..., 3], bm * alpha * (.4 if far else 1))
            if st['glow'] and not far: glow = bm
        if LH is not None:
            bm = border_mask(LH, y0, y1, highlight[1] * ss) * m; img[..., :3] += bm[..., None] * (np.array(to_rgb(highlight[2])) - img[..., :3]); img[..., 3] = np.maximum(img[..., 3], bm)
        ia = img[..., 3:4]; acc = np.concatenate([img[..., :3] * ia, ia], -1) + acc * (1 - ia)
    if st['outline']:
        lw = st['outline'] * t.extra['pt'] * ss; k = int(np.ceil(lw + 2)); lo = max(y0 - k, 0); M = G.face[lo:y1 + k] >= 0
        if not M.all():
            d = ndi.distance_transform_edt(M)[y0 - lo:y1 - lo]; o = np.clip(lw - d + .5, 0, 1) * m; acc[..., :3] += o[..., None] * (np.array(to_rgb(st['outline_color'])) * acc[..., 3:] - acc[..., :3])
    # box filter in linear light
    box = lambda q: q.reshape(-1, ss, w // ss, ss, *q.shape[2:]).mean((1, 3))
    lin = box(np.concatenate([srgb2lin(np.where(acc[..., 3:] > 0, acc[..., :3] / np.maximum(acc[..., 3:], 1e-9), 0)) * acc[..., 3:], acc[..., 3:]], -1))
    return np.concatenate([lin2srgb(lin[..., :3] / np.maximum(lin[..., 3:], 1e-9)), lin[..., 3:]], -1), None if glow is None else box(glow)


def vector_tile(t: Tile, res=7.0, relief=0., detail=1.0, lines=False):
    """Region paths, sulcal relief shapes and outline for a view (coordinates in mm from the tile's top-left)."""
    from .vector import RegionPaths, filled_shapes
    W, H = np.ceil(t.size_mm * res).astype(int); p = merge(t.parts); g = rasterize(p.v @ t.M.T, p.f, W, H, res, (t.lo + t.hi) / 2, cull=not t.extra.get('flat'))
    L = g.labels(p.lab, label_weights(p)); L = np.where(ndi.binary_opening(L >= 0, iterations=1), L, -1); t.labels = L; t.px_per_mm = res; rp = RegionPaths(L, sigma=2.4 / detail, eps=.28 / detail, min_px=int(1.2 * res ** 2 * .35)); out = dict(rp=rp, res=res, shapes=[])
    if relief and p.ao is not None:
        m = g.mask; A = np.zeros(L.shape); A[m] = 1 - g.interp(p.ao); fill = ndi.distance_transform_edt(~m, return_distances=False, return_indices=True); A = np.where(m, A, A[tuple(fill)])
        inner = ndi.distance_transform_edt(m); D = np.where(m, g.depth, 0); D = np.where(m, D, D[tuple(fill)])
        jump = np.where(m, ndi.maximum_filter(D, 3) - D, 0); ink = ndi.gaussian_filter(A, .10 * res)
        if lines:      # thin creases of the folding pattern plus the edges where one gyrus covers another
            sm = lambda q: ndi.gaussian_filter(q, .22 * res); crease = sm(A) - ndi.gaussian_filter(A, 1.5 * res)
            ink = np.clip(crease / .20, 0, 1) * np.clip((sm(A) - .38) / .25, 0, 1) + .9 * np.clip(ndi.gaussian_filter(np.clip(jump / 2.5, 0, 1), .12 * res) * 2.2, 0, 1)
        ink = np.where(inner > .3 * res, ink, 0)
        out['ink'] = ink; out['shape'] = lambda lev, tf, mn=1.2: filled_shapes(ink, lev, 0, tf, min_area=mn * res ** 2, eps=.4 / detail)
    t.extra['vec'] = out
    return t
