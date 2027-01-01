"""Self-contained interactive HTML (WebGL 2, no server, no internet)."""
from __future__ import annotations

import base64
import gzip
import html as _html
import json
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap, Normalize, TwoSlopeNorm, to_hex

from .atlases import hemi_key, load_atlas
from .figure import _is_volume, _npz, _prep, _vertex_dict, make_scale, region_colors, sub_parts
from .mapping import volume_to_surface
from .palettes import table, viewer_maps
from .raster import corner_weights
from .surfaces import fsaverage_arrays, load_surface


class BrainHTML:
    def __init__(self, text): self.text = text
    def save(self, path):
        p = Path(path).expanduser(); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(self.text, encoding='utf-8'); return p
    def _repr_html_(self): return f'<iframe srcdoc="{_html.escape(self.text)}" style="width:100%;height:560px;border:0;border-radius:8px"></iframe>'


def _z(a, dt): return base64.b64encode(gzip.compress(np.ascontiguousarray(a, dt).tobytes(), 6)).decode()


def _mesh(hemi, states, f, lab, scalar=None, ghost=False):
    """states: list of (vertices, normals, ao)."""
    fin = np.isfinite(states[0][0][f]).all((1, 2)); f = f[fin]; states = [(np.nan_to_num(v), np.nan_to_num(n), a) for v, n, a in states]     # flat maps have no position for the medial wall
    m = max(np.abs(v).max() for v, _, _ in states); sc = m / 32000; pos_, W = corner_weights(f, lab)
    w = np.zeros((len(f), 3, 4), np.uint8); same = pos_ < 0; w[same, :, 0] = 255; w[~same, :, :3] = np.rint(W[pos_[~same]] * 255); w[..., 3] = 255
    d = dict(hemi=hemi, ghost=ghost, scale=float(sc), pos=[_z(np.rint(v / sc), '<i2') for v, _, _ in states], faces=_z(f, '<u4'), lab=_z(lab, '<u2'), w=_z(w, 'u1'),
             nrm=[_z(np.rint(np.c_[(n + 1) / 2, np.ones(len(v)) if a is None else a] * 255), 'u1') for v, n, a in states])
    if scalar is not None: d['scalar'] = _z(np.where(np.isfinite(scalar), scalar, 1e31), '<f4')
    return d


def _page(meshes, A, values, own, cols, NORM, CM, *, title, label, theme, extent, view, threshold, hemi, style, cm_name, borders=True):
    maps = viewer_maps(); rev = False
    if CM is not None:      # the map used in Python, looked up in the menu or added to it
        t = table(CM); enc = lambda x: base64.b64encode(np.ascontiguousarray(x).tobytes()).decode(); base = cm_name[:-2] if cm_name.endswith('_r') else cm_name; known = next((v[base] for v in maps.values() if base in v), None)
        if known is not None and known == enc(t): cm_name = base
        elif known is not None and known == enc(t[::-1]): cm_name, rev = base, True
        else: cm_name = f'{cm_name} (yours)'; maps = {'This figure': {cm_name: enc(t)}, **maps}
    c = getattr(NORM, 'vcenter', None)
    D = dict(meshes=meshes, names=A.names if A is not None else [], values=None if values is None else [None if not np.isfinite(x) else float(x) for x in values], colors=[to_hex(q) for q in cols] if own else None, cmaps=maps, cmap=cm_name or 'lux_seq', reverse=rev,
             vmin=float(NORM.vmin) if NORM is not None else 0., vmax=float(NORM.vmax) if NORM is not None else 1., center=c, title=title, label=label, theme=theme, extent=float(extent), view=view, threshold=threshold or 0, hemi=hemi, style=style, borders=borders)
    t = (Path(__file__).parent / 'viewer.html').read_text(encoding='utf-8')
    return BrainHTML(t.replace('__TITLE__', _html.escape(title or 'Brain map')).replace('__DATA__', json.dumps(D, separators=(',', ':')).replace('</', '<\\/')))


def _norm(own, pool, cmap, norm, *norm_kw, vertex=False):
    if own: return None, None, None
    N, C = make_scale(pool, cmap, norm, *norm_kw)
    if type(N) not in (Normalize, TwoSlopeNorm):      # the page scales linearly, so any other norm is built into the colour table
        if vertex: raise ValueError(f'the interactive page cannot show vertex data with {type(N).__name__}; transform the values first (e.g. log10) and use a linear range')
        k = 65536; x = N.vmin + (np.arange(k) + .5) / k * (N.vmax - N.vmin); C = ListedColormap(np.asarray(C(N(x)))[:, :3], C.name + ' ' + type(N).__name__); N = Normalize(N.vmin, N.vmax)
    return N, C, C.name


STYLE_ID = {'studio': 0, 'matte': 0, 'midnight': 0, 'blender': 1, 'glass': 2, 'holo': 3}


def plot_interactive(values=None, atlas='dk', *, mesh='fsaverage6', surface='pial', inflate=0., full_resolution=False, style='studio', hemi=None, hemi_order='LR', cmap=None, vmin=None, vmax=None, center=None, symmetric=False, robust=False, norm=None,
                     threshold=None, colors=None, title=None, cbar_label=None, theme='light', view=(-90, 0), space='MNI152', save=None):
    """Interactive cortex: rotate, zoom, inflate, split, restyle, rescale and hover for region names.

    fsaverage and UNC meshes are shown with their 40,962 nested vertices per
    hemisphere (set ``full_resolution=True`` for 163,842; about 4x larger file).
    """
    hemi = hemi_key(hemi); S = load_surface('fsaverage' if mesh == 'fsaverage6' else mesh, surface, inflate); nested = S.n[0] == 163842 and not full_resolution and S.mesh != 'custom' and not S.kind.startswith('flat')
    vert = volume_to_surface(values, S.mesh, space) if _is_volume(values) else (_vertex_dict(values, S) if values is not None else None)
    A = load_atlas(atlas) if atlas is not None else None
    if A is None and vert is None: raise ValueError('give an atlas for region values')
    if vert is not None and colors is not None: raise ValueError('colors gives one colour per region; for vertex or volume data use cmap')
    lab = A.vertex_labels(S) if A is not None else {h: np.zeros(len(S[h].v), int) for h in 'LR'}
    own = values is None or colors is not None; reg = None
    if vert is None: reg = _prep(values, A, hemi, hemi_order, None)
    elif S.L.cortex is not None: vert = {h: np.where(S[h].cortex, vert[h], np.nan) for h in 'LR'}
    pool = reg if vert is None else np.r_[vert['L'], vert['R']]; cols = None
    if own: cols = region_colors(A, colors, '#C9CBCF')
    N, C, cn = _norm(own, pool, cmap, norm, vmin, vmax, center, symmetric, robust, vertex=vert is not None)
    try: B = load_surface(S.mesh, 'inflated') if surface not in ('inflated', 'very_inflated', 'flat', 'sphere') and S.mesh != 'custom' else None
    except ValueError: B = None
    ms = []; ext = 0; F = fsaverage_arrays(); both = np.concatenate([S.L.v, S.R.v]); c = (np.nanmin(both, 0) + np.nanmax(both, 0)) / 2; c[0] = 0
    sep = 0. if np.nanmax(S.L.v[:, 0]) < np.nanmin(S.R.v[:, 0]) + 6 else None
    for h in ('LR' if hemi is None else hemi):
        n = 40962 if nested else len(S[h].v); f = F[('lh' if h == 'L' else 'rh') + '_faces6'] if nested else S[h].f; sgn = -1 if h == 'L' else 1
        off = 0. if sep == 0. else (-2 - np.nanmax(S.L.v[:, 0]) if h == 'L' else 2 - np.nanmin(S.R.v[:, 0]))
        st = [((S[h].v - c + [off, 0, 0])[:n], S[h].normals[:n], None if S[h].ao is None else S[h].ao[:n])]
        if B is not None:
            v = B[h].v - B[h].v.mean(0); v = v + [-(sgn * v[:, 0]).min() * sgn + sgn * 2, 0, 0] + [0, *(S[h].v.mean(0) - c)[1:]]
            st.append((v[:n], B[h].normals[:n], B[h].ao[:n]))
        ext = max(ext, max(np.nanmax(np.abs(q[0])) for q in st[:1]) * 1.12); ms.append(_mesh(h, st, f, lab[h][:n], None if vert is None else np.asarray(vert[h])[:n]))
    if hemi in ('L', 'R') and view == (-90, 0): view = (-90, 0) if hemi == 'L' else (90, 0)
    out = _page(ms, A, reg if vert is None and not own else None, own, cols, N, C, title=title, label=cbar_label, theme='dark' if style == 'holo' else theme, extent=ext, view=list(view), threshold=threshold, hemi=hemi, style=STYLE_ID.get(style, 0), cm_name=cn, borders=A is not None)
    if save: out.save(save)
    return out


def plot_interactive_subcortex(values=None, atlas='aseg', *, cortex=True, style='studio', hemi=None, hemi_order='LR', cmap=None, vmin=None, vmax=None, center=None, symmetric=False, robust=False, norm=None, threshold=None, colors=None,
                               title=None, cbar_label=None, theme='light', view=(-35, 15), save=None):
    """Interactive deep grey matter, optionally inside a translucent cortex."""
    hemi = hemi_key(hemi); A = load_atlas(atlas); reg = _prep(values, A, hemi, hemi_order, None); own = values is None or colors is not None
    cols = region_colors(A, colors, '#C9CBCF') if own else None; N, C, cn = _norm(own, reg, cmap, norm, vmin, vmax, center, symmetric, robust)
    P = sub_parts(A.name); hs = 'LR' if hemi is None else hemi; ms = []; S = load_surface('fsaverage', 'pial'); F = fsaverage_arrays()
    allv = np.concatenate([S[h].v for h in 'LR'] if cortex else [P[h].v for h in hs if h in P]); c = (allv.min(0) + allv.max(0)) / 2; ext = np.abs(allv - c).max() * 1.05
    for h in hs:
        if h in P: p = P[h]; ms.append(_mesh(h, [(p.v - c, p.n, p.ao)], p.f, p.lab))
    if cortex:
        for h in hs: ms.append(_mesh(h, [((S[h].v - c)[:40962], S[h].normals[:40962], S[h].ao[:40962])], F[('lh' if h == 'L' else 'rh') + '_faces6'], np.zeros(40962, int), ghost=True))
    out = _page(ms, A, reg if not own else None, own, cols, N, C, title=title, label=cbar_label, theme='dark' if style == 'holo' else theme, extent=ext, view=list(view), threshold=threshold, hemi=hemi, style=STYLE_ID.get(style, 0), cm_name=cn)
    if save: out.save(save)
    return out
