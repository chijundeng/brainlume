"""Several maps in one figure with one colour scale."""
from __future__ import annotations

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

from .figure import MM, RC, BrainFigure, _cbar, _colorbar, _is_volume, _Measured, make_norm, pick_cmap, plot_brain
from .styles import get_style


class _Host:
    measure = False; scale = None


def plot_many(maps, *, titles=None, ncols=None, same_scale=True, share_norm=True, width_mm=179., panel_gap_mm=3., dpi=600, colorbar=True, cbar_label=None, cbar_ticks=None, cbar_digits=None, cbar_length_mm=30.,
              cmap=None, vmin=None, vmax=None, center=None, symmetric=False, robust=False, font_size=6., margin_mm=1., save=None, **kw):
    """Draw several maps as panels.

    maps
        list of value vectors, or of dicts with any :func:`plot_brain` argument,
        e.g. ``[dict(values=x, mesh='unc-1'), dict(values=x, mesh='unc-12')]``.
    same_scale
        one mm scale for all panels, so different meshes keep their true relative size.
    share_norm
        one colour range computed over all panels (needed for a single colour bar).
    """
    items = [dict(m) if isinstance(m, dict) and 'values' in m else dict(values=m) for m in maps]; n = len(items)
    if titles is not None:
        if len(titles) != n: raise ValueError(f'{len(titles)} titles for {n} maps')
        for i, t in zip(items, titles): i['title'] = t
    nc = ncols or min(n, 4); nr = int(np.ceil(n / nc)); st = get_style(kw.get('style', 'studio'), **(kw.get('style_kw') or {}))
    if kw.get('background'): st['background'] = kw['background']
    bar = (11. if cbar_label else 9.) if colorbar else 0.; pw = (width_mm - 2 * margin_mm - panel_gap_mm * (nc - 1)) / nc
    base = dict(kw, width_mm=pw, dpi=dpi, colorbar=False, font_size=font_size)
    # shared colour scale from exactly the values that will be drawn
    N = C = None
    if share_norm and all(i.get('values') is not None for i in items):
        pool = np.concatenate([_pool({**kw, **i}) for i in items]); N = make_norm(pool, vmin, vmax, center, symmetric, robust); C = pick_cmap(cmap, pool, symmetric); base.update(norm=N, cmap=C)
    else: base.update(vmin=vmin, vmax=vmax, center=center, symmetric=symmetric, robust=robust, cmap=cmap)
    h = _Host(); h.measure = True; M = []
    for i in items:
        try: plot_brain(**{**base, **i}, _host=h)
        except _Measured as e: M.append(e.args)
    s = min(m[0] for m in M) if same_scale else None; hs = [m[1] + m[2] * (s or m[0]) for m in M]; rows = [max(hs[k * nc:(k + 1) * nc]) for k in range(nr)]
    H = 2 * margin_mm + sum(rows) + panel_gap_mm * (nr - 1) + (bar if N is not None and colorbar else 0); px = lambda v: int(round(v * MM * dpi)); FW, FH = px(width_mm), px(H)
    fig = Figure(figsize=(FW / dpi, FH / dpi), dpi=dpi); fig.set_facecolor(st['background']); out = []; h.measure = False; h.scale = s; h.fig, h.FW, h.FH = fig, FW, FH
    for k, i in enumerate(items):
        r, c = divmod(k, nc); h.x = margin_mm + c * (pw + panel_gap_mm); h.y = margin_mm + sum(rows[:r]) + r * panel_gap_mm; h.height = rows[r]; out.append(plot_brain(**{**base, **i}, _host=h))
    with mpl.rc_context(RC):
        if N is not None and colorbar:
            cb = _cbar(True, 'bottom', cbar_label, N, C, cbar_ticks, None, cbar_digits, cbar_length_mm / (width_mm - 2 * margin_mm), 1.6, kw.get('threshold'), st['nan'], font_size)
            _colorbar(fig, cb, st, font_size, width_mm, H, margin_mm, (0, H - bar), margin_mm, width_mm - 2 * margin_mm, 0, 0)
    hd = ['panel'] + out[0].header; rows_ = [[i.get('title', str(k + 1)), *r] for k, (i, f) in enumerate(zip(items, out)) for r in f.rows]
    f = BrainFigure(fig, rows_, hd, dict(titles={k: v for q in out for k, v in q.meta['titles'].items()}), dpi, kw.get('transparent', False)); f.tiles = [t for q in out for t in q.tiles]
    if save: f.save(save)
    return f


def _pool(a):
    from .atlases import load_atlas
    from .figure import _vertex_dict
    from .mapping import volume_to_surface
    from .surfaces import load_surface
    v = a['values']; S = load_surface(a.get('mesh', 'fsaverage'), a.get('surface') or 'pial')
    d = volume_to_surface(v, S.mesh, a.get('space', 'MNI152'), a.get('depths', (.5,)), a.get('interp', 'linear')) if _is_volume(v) else _vertex_dict(v, S)
    x = np.concatenate([d['L'], d['R']]) if d is not None else load_atlas(a.get('atlas', 'dk')).align(v, a.get('hemi'), a.get('hemi_order', 'LR')); return x[np.isfinite(x)]
