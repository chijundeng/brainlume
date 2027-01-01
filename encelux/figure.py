"""Public plotting functions and figure layout."""
from __future__ import annotations

import csv
import logging
import warnings
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.colors import BoundaryNorm, Colormap, ListedColormap, Normalize, TwoSlopeNorm, to_rgb, to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from scipy import ndimage as ndi

from . import palettes
from .atlases import Atlas, hemi_key, load_atlas
from .mapping import _load_img, _sample, _space, M305_152, surface_to_surface, volume_to_surface
from .render import Part, project, shade_tile, vector_tile
from .styles import get_style
from .surfaces import DATA, Surface, _npz, canonical_mesh, load_surface

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)     # Helvetica falls back to Arial/Liberation quietly
MM = 1 / 25.4
FONT = ['Helvetica', 'Helvetica Neue', 'Arial', 'Liberation Sans', 'DejaVu Sans']
RC = {'font.family': 'sans-serif', 'font.sans-serif': FONT, 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': .5, 'font.weight': 'normal',
      'axes.unicode_minus': True, 'svg.hashsalt': 'encelux', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Helvetica'}

LAYOUTS = {
    'grid': [['L-lateral', 'R-lateral'], ['L-medial', 'R-medial']],
    'row': [['L-lateral', 'L-medial', 'R-medial', 'R-lateral']],
    'column': [['L-lateral'], ['L-medial'], ['R-medial'], ['R-lateral']],
    'lateral': [['L-lateral', 'R-lateral']], 'medial': [['L-medial', 'R-medial']],
    'dorsal': [['both-dorsal']], 'ventral': [['both-ventral']],
    'full': [['L-lateral', 'both-dorsal', 'R-lateral'], ['L-medial', 'both-ventral', 'R-medial']],
    'all': [['L-lateral', 'both-dorsal', 'R-lateral'], ['L-medial', 'both-ventral', 'R-medial'], ['both-anterior', 'both-posterior']],
}
SUB_LAYOUTS = {**LAYOUTS, 'grid': [['L-lateral', 'R-lateral'], ['L-medial', 'R-medial']], 'overview': [['both-anterior', 'both-dorsal', 'R-lateral']],
               'full': [['L-lateral', 'both-anterior', 'R-lateral'], ['L-medial', 'both-dorsal', 'R-medial']]}


def parse_layout(layout, hemi=None, presets=LAYOUTS):
    if isinstance(layout, str):
        if layout in presets: rows = presets[layout]
        elif '-' in layout or layout in ('lateral', 'medial', 'dorsal', 'ventral', 'anterior', 'posterior'): rows = [[layout]]
        else: raise ValueError(f'unknown layout {layout!r}; use {", ".join(presets)}, or a nested list such as [["L-lateral", "R-lateral"]]')
    else: rows = layout if isinstance(layout[0], list) else [layout]
    out = []; hemi = hemi_key(hemi)
    for r in rows:
        q = []
        for c in r:
            if c is None: continue
            if isinstance(c, str):
                h, _, v = c.partition('-')
                if not v: h, v = (hemi or 'both'), h
            else: h, v = c
            h = {'l': 'L', 'lh': 'L', 'left': 'L', 'r': 'R', 'rh': 'R', 'right': 'R', 'both': 'both', 'b': 'both'}.get(str(h).lower())
            if h is None: raise ValueError(f'bad view {c!r}: start with L-, R- or both-')
            if hemi in ('L', 'R'):
                if h == 'both': h = hemi
                elif h != hemi: continue
            q.append((h, v))
        if q: out.append(q)
    if not out: raise ValueError('the layout has no view left for this hemisphere')
    return out


def make_norm(x, vmin, vmax, center, symmetric, robust):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0: x = np.array([0., 1.])
    lo, hi = (np.percentile(x, [2, 98]) if robust else (x.min(), x.max()))
    if symmetric:
        c = 0. if center is None else center; m = max(abs(vmin - c) if vmin is not None else 0, abs(vmax - c) if vmax is not None else 0) or max(abs(lo - c), abs(hi - c)) or 1.
        return Normalize(c - m, c + m)
    lo = lo if vmin is None else vmin; hi = hi if vmax is None else vmax
    if lo > hi: raise ValueError(f'vmin ({lo:g}) is larger than vmax ({hi:g})')
    if lo == hi: lo, hi = lo - .5, hi + .5
    if center is not None:
        if lo < center < hi: return TwoSlopeNorm(center, lo, hi)
        # all data on one side: keep the middle colour at ``center`` by extending the free end
        if center <= lo and vmin is None: return Normalize(2 * center - hi, hi)
        if center >= hi and vmax is None: return Normalize(lo, 2 * center - lo)
        warnings.warn(f'center={center:g} is outside the range {lo:g} to {hi:g} and is ignored', stacklevel=3)
    return Normalize(lo, hi)


def pick_cmap(cmap, x, symmetric):
    if cmap is None:
        x = np.asarray(x, float); x = x[np.isfinite(x)]; cmap = 'lux_div' if (symmetric or (len(x) and x.min() < 0 < x.max())) else 'lux_seq'
    if isinstance(cmap, Colormap): return cmap
    if isinstance(cmap, (list, tuple)):
        from matplotlib.colors import LinearSegmentedColormap
        return LinearSegmentedColormap.from_list('custom', cmap)
    return palettes.get_cmap(cmap)


def make_scale(x, cmap=None, norm=None, vmin=None, vmax=None, center=None, symmetric=False, robust=False):
    """(norm, colour map). Without a ``cmap``, signed data get a diverging map whose middle colour is zero."""
    if norm is not None:
        if not isinstance(norm, Normalize): raise ValueError('norm must be a matplotlib Normalize')
        x = np.asarray(x, float); x = x[np.isfinite(x)]
        if not norm.scaled(): norm.autoscale_None(x if len(x) else np.array([0., 1.]))
        return norm, pick_cmap(cmap, x, symmetric)
    if cmap is None:
        q = np.asarray(x, float); q = q[np.isfinite(q)]; lo = vmin if vmin is not None else (q.min() if len(q) else 0); hi = vmax if vmax is not None else (q.max() if len(q) else 1); signed = lo < 0 < hi
        cmap = 'lux_div' if symmetric or center is not None or signed else 'lux_seq'
        if signed and center is None and not symmetric:
            if vmin is None and vmax is None: symmetric = True
            else: center = 0.
    return make_norm(x, vmin, vmax, center, symmetric, robust), pick_cmap(cmap, x, symmetric)


def region_colors(A, colors, nan):
    """One RGB per region from a list in atlas order or a dict by name ('L_insula', 'lh_insula', or 'insula' for both sides)."""
    if colors is None: return A.colors
    if not hasattr(colors, 'items'):
        if len(colors) != len(A): raise ValueError(f'atlas {A.name!r} has {len(A)} regions but {len(colors)} colours were given')
        return np.array([to_rgb(c) for c in colors])
    out = np.tile(to_rgb(nan), (len(A), 1)).astype(float); one = {}
    for k, c in colors.items():
        both = [i for i, r in enumerate(A.table) if r['label'] == k]
        if both: out[both] = to_rgb(c)
        else: one[k] = c
    if one:
        ks = list(one); i = _quiet(A._by_name, {k: j for j, k in enumerate(ks)}, None)
        for u in np.flatnonzero(np.isfinite(i)): out[u] = to_rgb(one[ks[int(i[u])]])
    return out


class BrainFigure:
    """Result of a plot call: a matplotlib figure plus the exact data drawn."""

    def __init__(self, fig, rows, header, meta, dpi, transparent=False, html=None):
        self.fig, self.rows, self.header, self.meta, self.dpi, self.transparent, self._html = fig, rows, header, meta, dpi, transparent, html
        self.tiles = []; self.caption = None

    @property
    def size_mm(self): return tuple(round(float(v / MM), 2) for v in self.fig.get_size_inches())

    def data(self):
        import pandas as pd
        return pd.DataFrame(self.rows, columns=self.header)

    def save(self, path, dpi=None, save_data=True, caption=None, transparent=None):
        """Save as .png .tif .jpg .pdf .svg .eps or .html.

        Next to the figure it writes ``<name>_data.csv`` with every value drawn
        and, if a caption is given, ``<name>_legend.txt``.
        """
        p = Path(path).expanduser(); p.parent.mkdir(parents=True, exist_ok=True); ext = p.suffix.lower()
        if ext in ('.html', '.htm'):
            if self._html is None: raise ValueError('this figure has no interactive version')
            self._html().save(p)
        else:
            tr = self.transparent if transparent is None else transparent
            kw = {}
            if ext in ('.tif', '.tiff'): kw['pil_kwargs'] = {'compression': 'tiff_lzw'}
            if ext in ('.svg',): kw['metadata'] = {'Date': None, 'Creator': 'encelux'}
            with mpl.rc_context(RC): self.fig.savefig(p, dpi=dpi or self.dpi, transparent=tr, facecolor='none' if tr else self.fig.get_facecolor(), **kw)
            if ext == '.svg': _svg_titles(p, self.meta.get('titles', {}))
        if save_data:
            with open(p.with_name(p.stem + '_data.csv'), 'w', newline='', encoding='utf-8-sig') as f:
                w = csv.writer(f); w.writerow(self.header); w.writerows(self.rows)
        cap = caption or self.caption
        if cap: p.with_name(p.stem + '_legend.txt').write_text(cap.strip() + '\n', encoding='utf-8')
        return p

    def show(self):
        from IPython.display import display
        display(self.fig)

    def _repr_png_(self):
        import io
        b = io.BytesIO()
        with mpl.rc_context(RC): self.fig.savefig(b, format='png', dpi=min(self.dpi, 300), facecolor=self.fig.get_facecolor())
        return b.getvalue()


def _svg_titles(p, titles):
    """Name every region path (hover text in browsers, layer names in Illustrator/Inkscape)."""
    import re
    from xml.sax.saxutils import escape
    s = p.read_text(encoding='utf-8')
    s = re.sub(r'(?<= d=")[^"]+', lambda m: re.sub(r'-?\d+\.\d{3,}', lambda q: f'{float(q.group()):.2f}', m.group()).replace(' \n', '\n'), s)      # 0.01 pt is far below any printer
    def f(m):
        t = titles.get(m.group(1)); return m.group(0) + (f'<title>{escape(t)}</title>' if t else '')
    p.write_text(re.sub(r'<g id="(region_[^"]+)">', f, s), encoding='utf-8')


# --------------------------------------------------------------------------- composition
class _Measured(Exception):
    pass


def compose(tiles, st, *, width_mm, height_mm, dpi, title, colorbar, hemi_labels, font_size, gap_mm, row_gap_mm, margin_mm, background, draw_tile, zoom, legend=None, title_size=None, view_labels=False, host=None):
    """Place tiles at one common scale (all views are true to relative size)."""
    wmm = max(sum(t.size_mm[0] for t in r) for r in tiles); hmm = sum(max(t.size_mm[1] for t in r) for r in tiles); nr = len(tiles); nc = max(map(len, tiles))
    fs = font_size; pt = 1 / 72 / MM; top = (fs + 1.5) * pt + .8 if title else 0; lab = fs * pt + .6 if (hemi_labels or view_labels) else 0
    cb = colorbar; cbw = cbh = 0
    if cb and cb['location'] in ('right', 'left'): cbw = 1.6 + 1.5 + cb['text_mm'] + .3 + (fs * pt + .8 if cb['label'] else 0)
    if cb and cb['location'] in ('bottom', 'top'): cbh = 1.6 + 1.4 + fs * pt + 1.6 + (fs * pt + .8 if cb['label'] else 0)
    if legend: cbh += legend['h'] + 1.5
    avail = width_mm - 2 * margin_mm - cbw - gap_mm * (nc - 1); s = avail / wmm * zoom
    need = lambda s: hmm * s + row_gap_mm * (nr - 1) + 2 * margin_mm + top + cbh + lab
    if height_mm:
        if need(s) > height_mm: s = (height_mm - (need(s) - hmm * s)) / hmm
        if s <= 0: raise ValueError('height_mm is too small for this layout')
        H = height_mm
    else: H = need(s)
    if host is not None:
        if host.measure: raise _Measured(s, H - hmm * s, hmm)
        if host.scale: s = host.scale
        H = host.height
    px = lambda mm: int(round(mm * MM * dpi))
    if host is None:
        FW, FH = px(width_mm), px(H); ox = oy = 0; fig = Figure(figsize=(FW / dpi, FH / dpi), dpi=dpi); fig.set_facecolor(background)
    else: fig, FW, FH, ox, oy = host.fig, host.FW, host.FH, px(host.x), px(host.y)
    y = margin_mm + top + (cbh if cb and cb['location'] == 'top' else 0) + lab + (H - need(s)) / 2; x_left = margin_mm + (cbw if cb and cb['location'] == 'left' else 0)
    y0 = y; field_w = width_mm - 2 * margin_mm - cbw
    for r in tiles:
        rh = max(t.size_mm[1] for t in r) * s; rw = sum(t.size_mm[0] for t in r) * s + gap_mm * (len(r) - 1); x = x_left + (field_w - rw) / 2
        for t in r:
            w, h = t.size_mm * s; X, Y = ox + px(x), oy + px(y + (rh - h) / 2); W, Hh = (np.maximum(np.rint(t.size_mm * s * MM * dpi), 1)).astype(int)
            t.extra['box'] = (X, Y, W, Hh); ax = fig.add_axes([X / FW, 1 - (Y + Hh) / FH, W / FW, Hh / FH]); ax.set_axis_off(); ax.set_xlim(0, t.size_mm[0]); ax.set_ylim(t.size_mm[1], 0); ax.patch.set_alpha(0)
            draw_tile(ax, t, s * MM * dpi, dpi)
            if hemi_labels and t.hemi in 'LR' and r is tiles[0]: fig.text((X + W / 2) / FW, 1 - (oy + px(y - lab + .2)) / FH, {'L': 'Left', 'R': 'Right'}[t.hemi] if hemi_labels is True else hemi_labels[t.hemi], ha='center', va='top', fontsize=fs, color=st['ink'])
            if view_labels and not hemi_labels: fig.text((X + W / 2) / FW, 1 - (Y + Hh + px(.2)) / FH, str(t.view).capitalize(), ha='center', va='top', fontsize=fs, color=st['ink'])
            x += w + gap_mm
        y += rh + row_gap_mm
    body = (y0, y - row_gap_mm)
    if title: fig.text((ox + px(width_mm) / 2) / FW, 1 - (oy + px(margin_mm)) / FH, title, ha='center', va='top', fontsize=title_size or fs + 1, color=st['ink'])
    if cb: _colorbar(fig, cb, st, fs, width_mm, H, margin_mm, body, x_left, field_w, cbw, top)
    if legend: _legend(fig, legend, st, fs, width_mm, H, margin_mm)
    return fig, s


def _fmt(v, digits):
    if digits is not None: return f'{v:.{digits}f}'.replace('-', '\u2212')
    if 99.5 <= abs(v) < 1e5: s = f'{v:.0f}'
    else: s = next((q for q in (f'{v:.2g}', f'{v:.3g}') if abs(float(q) - v) <= .01 * abs(v)), f'{v:.3g}')      # the label is within 1% of the tick
    return s.replace('-', '\u2212')


def _colorbar(fig, cb, st, fs, W, H, margin, body, xl, fw, cbw, top):
    vert = cb['location'] in ('right', 'left'); norm, cm = cb['norm'], cb['cmap']; n = 256; th = cb['thickness']
    if vert:
        L = min(cb['length'] * (body[1] - body[0]), body[1] - body[0]); y = (body[0] + body[1] - L) / 2; x = W - margin - cbw + 1.5 if cb['location'] == 'right' else margin + cbw - 1.5 - th
        ax = fig.add_axes([x / W, 1 - (y + L) / H, th / W, L / H])
    else:
        L = cb['length'] * fw; x = xl + (fw - L) / 2; y = body[1] + 1.4 if cb['location'] == 'bottom' else margin + top + (fs / 72 / MM + .8 if cb['label'] else 0)
        ax = fig.add_axes([x / W, 1 - (y + th) / H, L / W, th / H])
    b = np.linspace(0, 1, n + 1)
    if isinstance(norm, BoundaryNorm): v = np.linspace(norm.vmin, norm.vmax, n + 1); mid = (v[1:] + v[:-1]) / 2; col = np.asarray(cm(norm(mid)))
    else:
        v = np.asarray(norm.inverse(b) if not isinstance(norm, TwoSlopeNorm) else np.interp(b, [0, .5, 1], [norm.vmin, norm.vcenter, norm.vmax]), float); mid = np.interp((b[1:] + b[:-1]) / 2, b, v)
        col = cm((b[1:] + b[:-1]) / 2)
    if cb['threshold']: col[np.abs(mid) < cb['threshold']] = to_rgba(cb['nan'])
    q = np.arange(n + 1) / n
    if vert: m = ax.pcolormesh([0, 1], q, col.reshape(n, 1, 4), rasterized=False)
    else: m = ax.pcolormesh(q, [0, 1], col.reshape(1, n, 4))
    m.set_edgecolor('face'); m.set_linewidth(.15); m.set_antialiased(False)
    tk = cb['ticks']
    pos = [float(np.interp(t, v, b)) for t in tk]; lab = cb['ticklabels'] or [_fmt(t, cb['digits']) for t in tk]
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); a = ax.yaxis if vert else ax.xaxis; o = ax.xaxis if vert else ax.yaxis; o.set_visible(False)
    a.set_ticks(pos); a.set_ticklabels(lab); a.set_tick_params(length=1.5, width=.4, labelsize=fs, pad=1.2, color=st['ink'], labelcolor=st['ink'])
    if vert: (ax.yaxis.tick_right if cb['location'] == 'right' else ax.yaxis.tick_left)()
    for sp in ax.spines.values(): sp.set_visible(False)
    if cb['label']:
        if vert:
            r = cb['location'] == 'right'; X = (x + th + 1.6 + cb['text_mm']) if r else x - 1.5 - cb['text_mm'] - .8
            fig.text(X / W, 1 - (y + L / 2) / H, cb['label'], rotation=90, ha='left' if r else 'right', va='center', fontsize=fs, color=st['ink'])
        else:
            Y = y + th + 1.4 + fs / 72 / MM + .6 if cb['location'] == 'bottom' else y - .6
            fig.text((x + L / 2) / W, 1 - Y / H, cb['label'], ha='center', va='top' if cb['location'] == 'bottom' else 'bottom', fontsize=fs, color=st['ink'])


def _legend(fig, lg, st, fs, W, H, margin):
    row = fs / 72 / MM * 1.45; n = lg['ncol']; cw = (W - 2 * margin) / n
    for i, (t, c) in enumerate(lg['items']):
        r, k = divmod(i, n); x = margin + k * cw; y = H - margin - lg['h'] + r * row
        fig.patches.append(mpl.patches.Rectangle((x / W, 1 - (y + 1.6) / H), 1.6 / W, 1.6 / H, transform=fig.transFigure, facecolor=c, lw=0))
        fig.text((x + 2.3) / W, 1 - (y + .8) / H, t.replace('_', ' '), ha='left', va='center', fontsize=fs, color=st['ink'])


# --------------------------------------------------------------------------- scene
def cortex_parts(surface: Surface, labels, scalar, hemi_gap):
    out = {}; shift = {'L': 0., 'R': 0.}; k = surface.kind
    if not k.startswith(('flat', 'sphere')):
        l, r = np.nanmax(surface.L.v[:, 0]), np.nanmin(surface.R.v[:, 0]); anatomical = k.split('+')[0] in ('white', 'mid', 'pial') and '+' not in k and 'custom' not in k
        g = hemi_gap if hemi_gap is not None else (None if anatomical else 4.)
        if g is not None: shift = {'L': -g / 2 - l, 'R': g / 2 - r}
    else:
        w = {h: np.nanmax(np.abs(surface[h].v[:, :2])) for h in 'LR'}; shift = {'L': -w['L'] - 2, 'R': w['R'] + 2} if k.startswith('sphere') else shift
    for h in 'LR':
        m = surface[h]; v = m.v + [shift[h], 0, 0]
        out[h] = Part(v, m.f, m.normals, m.ao, m.sulc, labels[h], None if scalar is None else np.asarray(scalar[h], float), None if m.cortex is None else ~m.cortex, h)
    return out


def _is_volume(x):
    return hasattr(x, 'affine') or (isinstance(x, (str, Path)) and str(x).lower().endswith(('.nii', '.nii.gz', '.mgz', '.mgh')))


def _vertex_dict(x, surface):
    """Recognise vertex data: {'L','R'}, (lh, rh), or a concatenated vector of matching length."""
    nL, nR = surface.n
    if isinstance(x, dict) and set(x) <= {'L', 'R', 'lh', 'rh'} and all(np.ndim(v) == 1 and len(v) > 1 for v in x.values()):
        g = lambda a, b: np.asarray(x[a] if a in x else x[b], float) if (a in x or b in x) else None; d = {'L': g('L', 'lh'), 'R': g('R', 'rh')}
        for h, o, n, m in (('L', 'R', nL, nR), ('R', 'L', nR, nL)):          # one side given: the other is empty
            if d[h] is None: d[h] = np.full(n if len(d[o]) == m else len(d[o]), np.nan)
    elif isinstance(x, (tuple, list)) and len(x) == 2 and all(np.ndim(v) == 1 and len(v) > 1000 for v in x): d = {'L': np.asarray(x[0], float), 'R': np.asarray(x[1], float)}
    elif not hasattr(x, 'keys') and np.ndim(x) == 1 and len(x) == nL + nR: d = {'L': np.asarray(x, float)[:nL], 'R': np.asarray(x, float)[nL:]}
    else: return None
    if (len(d['L']), len(d['R'])) != (nL, nR):
        src = {163842: 'fsaverage', 40962: 'fsaverage6', 10242: 'fsaverage5', 32492: 'fslr32k'}.get(len(d['L']))
        if src is None or len(d['L']) != len(d['R']): raise ValueError(f'vertex data has {len(d["L"])}/{len(d["R"])} vertices but the surface has {nL}/{nR}')
        d = surface_to_surface(d, src, surface.mesh)
    return d


def _quiet(f, *a):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); return f(*a)


def _prep(values, atlas, hemi, hemi_order, threshold):
    x = atlas.align(values, hemi, hemi_order) if values is not None else np.full(len(atlas), np.nan)
    if threshold: x = np.where(np.abs(x) >= threshold, x, np.nan)
    return x


def _sig(pvalues, significant, alpha_level, atlas, hemi, hemi_order):
    if pvalues is not None: p = atlas.align(pvalues, hemi, hemi_order); return np.where(np.isfinite(p), p < alpha_level, False), p
    if significant is not None: return np.nan_to_num(atlas.align(np.asarray(significant, float) if not hasattr(significant, 'items') else significant, hemi, hemi_order)) > 0, None
    return None, None


def _anchor(L, u):
    """Pixel of region ``u`` farthest from its border."""
    m = L == u
    if not m.any(): return None
    r, c = np.nonzero(m); r0, c0 = r.min(), c.min(); box = np.pad(m[r0:r.max() + 1, c0:c.max() + 1], 1); d = ndi.distance_transform_edt(box); i, j = np.unravel_index(d.argmax(), d.shape)
    return j - 1 + c0 + .5, i - 1 + r0 + .5, d.max()


def _render(parts_by_hemi, layout, st, *, lut, cmap_fn, atlas, values, sig, sig_style, border_w, opacity, ss, detail, region_labels, sulc, only=None, shell_parts=None, shell_alpha=.12, flat=False):
    tiles = []
    for r in layout:
        q = []
        for h, v in r:
            ps = [parts_by_hemi[k] for k in ('LR' if h == 'both' else h) if k in parts_by_hemi]
            if not ps: continue
            t = project(ps + ([shell_parts[k] for k in ('LR' if h == 'both' else h)] if shell_parts else []), v, h if h != 'both' else 'L', pad=6. if st['ground'] else 1.); t.hemi = h; t.parts = ps; t.extra['flat'] = flat
            if shell_parts: t.extra['shell'] = [shell_parts[k] for k in ('LR' if h == 'both' else h)]
            q.append(t)
        if q: tiles.append(q)
    n = 0; titles = {}; names = atlas.names if atlas is not None else []

    def title(u):
        x = values[u - 1] if values is not None else np.nan; return names[u - 1] + (f' = {x:.4g}' if np.isfinite(x) else '')

    def draw(ax, t, px_per_mm, dpi):
        nonlocal n
        n += 1; lw = st['border'] if border_w is None else border_w; pt = dpi / 72; t.extra['pt'] = pt; hl = None
        if sig is not None and 'outline' in sig_style: hl = (np.flatnonzero(sig) + 1, max(lw * 1.8, .8) * pt, st['ink'])
        if st['vector']:
            _draw_vector(ax, t, st, lut, lw, detail, hl, title, titles, n, opacity)
        else:
            if t.extra.get('shell'): _with_shell(t, px_per_mm, st, cmap_fn, lut, lw * pt, ss, shell_alpha, opacity, hl)
            else: shade_tile(t, px_per_mm, st, cmap_fn, lut, lw * pt, ss, sulc, opacity, highlight=hl)
            img = t.rgba
            if st['ground']: img = _ground(img, st['ground'], pt)
            w, h = t.size_mm; H_, W_ = img.shape[:2]; pw, ph = W_ / t.px_per_mm, H_ / t.px_per_mm
            ax.imshow(np.clip(img, 0, 1), extent=(0, w, h, 0), interpolation='none', aspect='auto', zorder=1, resample=False)
        _annotate(ax, t, st, atlas, sig, sig_style, region_labels, dpi)
    return tiles, draw, titles


def _with_shell(t, px, st, cmap_fn, lut, bw, ss, shell_alpha, opacity, hl):
    """Subcortical structures inside a translucent cortex."""
    shade_tile(t, px, st, cmap_fn, lut, bw, ss, None, opacity, highlight=hl); inner, L, dep = t.rgba.copy(), t.labels.copy(), t.extra['depth']
    s2 = {**st, 'shell': None, 'border_alpha': 0, 'glow': 0, 'ground': 0, 'soft_shadow': 0, 'rim': 0, 'coat': 0, 'ao': .5, 'outline': 0, 'sss': 0}
    keep, t.parts = t.parts, t.extra['shell']; shade_tile(t, px, s2, cmap_fn, np.zeros_like(lut), 0, 1, None, 1.); sh = t.rgba.copy()
    from .raster import rasterize
    p = t.parts; H, W = L.shape; from .render import merge
    q = merge(p); g = rasterize(q.v @ t.M.T, q.f, W, H, px, (t.lo + t.hi) / 2); z = np.ones((H, W)); z[g.mask] = np.clip(g.interp(q.n @ t.M.T)[:, 2], 0, 1)
    a = sh[..., 3] * (shell_alpha + (.62 - shell_alpha) * np.clip(1 - ndi.gaussian_filter(z, .25 * px), 0, 1) ** 1.8); a = np.clip(a, 0, 1)
    dark = sum(to_rgb(st['background'])) < 1.5; ink = np.array(st['rim_color'] if st['rim'] > .5 else (.70, .78, .88)) if dark else np.array([.55, .60, .67]); col = ink * (.55 + .45 * np.clip(sh[..., :3].mean(-1, keepdims=True) * 2.5, 0, 1)) if dark else .35 * sh[..., :3] + .65 * ink
    front = a * .30; ia = inner[..., 3]; base_a = ia + a * (1 - ia); rgb = (inner[..., :3] * ia[..., None] + col * (a * (1 - ia))[..., None]) / np.maximum(base_a, 1e-9)[..., None]
    out_a = front + base_a * (1 - front); rgb = (col * front[..., None] + rgb * (base_a * (1 - front))[..., None]) / np.maximum(out_a, 1e-9)[..., None]
    t.rgba = np.concatenate([rgb, out_a[..., None]], -1); t.parts, t.labels = keep, L


def _ground(img, k, pt):
    """Soft shadow on the backdrop."""
    a = np.pad(img[..., 3], ((0, 0), (0, 0))); H, W = a.shape; s = ndi.shift(a, (H * .035, W * .012), order=1); s = .55 * ndi.gaussian_filter(s, H * .022) + .45 * ndi.gaussian_filter(s, H * .06)
    e = np.minimum.outer(np.minimum(np.arange(H), np.arange(H)[::-1]), np.full(W, 1e9)); e = np.minimum(e, np.minimum(np.arange(W), np.arange(W)[::-1])[None]); s = s * np.clip(e / (H * .04), 0, 1)
    s = np.clip(s * k, 0, 1); A = img[..., 3] + s * (1 - img[..., 3]); rgb = (img[..., :3] * img[..., 3:] + np.array([.16, .15, .17]) * (s * (1 - img[..., 3]))[..., None]) / np.maximum(A, 1e-9)[..., None]
    return np.concatenate([rgb, A[..., None]], -1)


def _draw_vector(ax, t, st, lut, lw, detail, hl, title, titles, n, opacity):
    vector_tile(t, res=7.0 * max(1., 60 / max(t.size_mm)) , relief=st['relief'], detail=detail, lines=st['lines']); V = t.extra['vec']; rp, res = V['rp'], V['res']; tf = lambda p: p / res
    H, W = t.labels.shape; wall_c, nan_c = to_rgb(st['wall']), to_rgb(st['nan'])
    for u in rp.labels():
        path = rp.path(u, tf)
        if path is None: continue
        c = lut[u] if u else None; fc = (*(c[:3] if c is not None and c[3] > 0 else (nan_c if u else wall_c)), opacity)
        gid = f'region_{n}_{u}'; ax.add_patch(PathPatch(path, facecolor=fc, edgecolor=fc, lw=.12, gid=gid, zorder=1, joinstyle='round')); titles[gid] = title(u) if u else 'no region'
    clip = PathPatch(rp.outline(tf), transform=ax.transData)
    if st['relief'] and 'shape' in V:
        dark = st['lines']; rc = st['outline_color'] if dark else '#1A1A1A'
        for lev, al in (((.66, .95),) if dark else ((.36, .28), (.50, .45), (.62, .7))):
            p = V['shape'](lev, tf)
            if p is not None: ax.add_patch(PathPatch(p, facecolor=rc, alpha=al * st['relief'], lw=0, zorder=2, gid=f'relief_{n}_{int(lev * 100)}'))
    if lw > 0 and st['border_alpha']:
        p = rp.borders(tf, wall=True)
        if p is not None: ax.add_patch(PathPatch(p, facecolor='none', edgecolor=st['border_color'], alpha=st['border_alpha'], lw=lw, zorder=3, gid=f'borders_{n}', capstyle='round', joinstyle='round'))
    if hl is not None:
        for u in hl[0]:
            p = rp.path(int(u), tf)
            if p is not None: ax.add_patch(PathPatch(p, facecolor='none', edgecolor=hl[2], lw=max(lw * 1.8, .8), zorder=4, gid=f'significant_{n}_{u}', joinstyle='round'))
    if st['outline']: ax.add_patch(PathPatch(rp.outline(tf), facecolor='none', edgecolor=st['outline_color'], lw=st['outline'], zorder=5, gid=f'outline_{n}', capstyle='round', joinstyle='round', clip_on=False))


def _annotate(ax, t, st, atlas, sig, sig_style, region_labels, dpi):
    if atlas is None: return
    todo = []
    if sig is not None and 'star' in sig_style: todo += [(int(u) + 1, '*', 8) for u in np.flatnonzero(sig)]
    if region_labels is not None and region_labels is not False:
        nm = atlas.table; ids = range(1, len(nm) + 1)
        if isinstance(region_labels, dict): todo += [(i, region_labels[k], 5) for i in ids for k in (nm[i - 1]['name'], nm[i - 1]['label']) if k in region_labels]
        elif region_labels is True: todo += [(i, nm[i - 1]['label'], 5) for i in ids]
        else: todo += [(i, nm[i - 1]['label'], 5) for i in ids if nm[i - 1]['name'] in set(region_labels) or nm[i - 1]['label'] in set(region_labels)]
    placed = []; todo = [(u, s, z, _anchor(t.labels, u)) for u, s, z in todo]; todo.sort(key=lambda q: -(q[3][2] if q[3] else 0))
    for u, s, size, a in todo:
        if a is None or a[2] / t.px_per_mm < (1.0 if s == '*' else 1.5): continue
        if s == '*': t.extra.setdefault('stars', set()).add(u)
        x, y = a[0] / t.px_per_mm, a[1] / t.px_per_mm
        if s != '*':         # largest regions first; a label that would collide or stick out is skipped
            k = ax.figure.get_size_inches()[0] / MM * ax.get_position().width / t.size_mm[0]; w, h = _text_mm(s, size) / k, size / 72 / MM / k; b = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            if b[0] < 0 or b[2] > t.size_mm[0] or any(b[0] < q[2] and q[0] < b[2] and b[1] < q[3] and q[1] < b[3] for q in placed): continue
            placed.append(b)
        import matplotlib.patheffects as pe
        dark = sum(to_rgb(st['background'])) < 1.5; fg = '#FFFFFF' if dark else '#1A1A1A'
        kw = dict(fontsize=size, ha='center', va='center_baseline' if s != '*' else 'center', clip_on=False)
        ax.text(x, y, s, color='none', zorder=9, path_effects=[pe.Stroke(linewidth=.8, foreground='#1A1A1A' if dark else '#FFFFFF', alpha=.75)], **kw)     # halo
        ax.text(x, y, s, color=fg, zorder=10, **kw)          # real, editable text


def _check_stars(tiles, sig, sig_style, atlas, hemi):
    """A star that did not fit must not pass for 'not significant'."""
    if sig is None or 'star' not in sig_style: return
    got = set().union(*(t.extra.get('stars', set()) for t in tiles)); miss = [atlas.names[u] for u in np.flatnonzero(sig) if u + 1 not in got and (hemi is None or atlas.hemis[u] in (hemi, 'B'))]
    if miss: warnings.warn(f'{len(miss)} significant region(s) are too small or hidden in these views to carry a star: {", ".join(miss[:8])}{" ..." if len(miss) > 8 else ""}. Add "outline" to sig_style or another layout', stacklevel=3)


def _check_sig_style(s):
    bad = [q for q in str(s).split('+') if q.strip() not in ('outline', 'star', 'fade')]
    if bad: raise ValueError(f"sig_style is 'outline', 'star', 'fade' or a combination such as 'outline+star', not {s!r}")


def _text_mm(s, size):
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    return TextPath((0, 0), str(s), prop=FontProperties(family=FONT, size=size)).get_extents().width / 72 / MM


def _cbar(on, location, label, norm, cmap, ticks, ticklabels, digits, length, thickness, threshold, nan, font_size):
    if not on: return None
    if ticks is None:
        if isinstance(norm, BoundaryNorm): ticks = list(norm.boundaries)
        else: ticks = [norm.vmin, norm.vcenter if isinstance(norm, TwoSlopeNorm) else (norm.vmin + norm.vmax) / 2 if type(norm) is Normalize else float(norm.inverse(.5)), norm.vmax]
    tk = [float(t) for t in ticks]; e = 1e-9 * abs(norm.vmax - norm.vmin); ok = [norm.vmin - e <= t <= norm.vmax + e for t in tk]
    if ticklabels is not None and len(ticklabels) != len(tk): raise ValueError(f'{len(ticklabels)} cbar_ticklabels for {len(tk)} ticks')
    if not all(ok):
        warnings.warn(f'colour-bar ticks outside {norm.vmin:g} to {norm.vmax:g} are left out: {[t for t, k in zip(tk, ok) if not k]}', stacklevel=3)
        ticklabels = None if ticklabels is None else [s for s, k in zip(ticklabels, ok) if k]; tk = [t for t, k in zip(tk, ok) if k] or [norm.vmin, norm.vmax]
        if ticklabels == []: ticklabels = None
    ticks = tk; w = max(_text_mm(s, font_size) for s in (ticklabels or [_fmt(t, digits) for t in tk]))
    if location not in ('right', 'left', 'top', 'bottom'): raise ValueError("cbar_location is 'right', 'left', 'top' or 'bottom'")
    return dict(location=location, label=label, norm=norm, cmap=cmap, ticks=ticks, ticklabels=ticklabels, digits=digits, length=length, thickness=thickness, threshold=threshold, nan=nan, text_mm=w)


def plot_brain(values=None, atlas='dk', *, mesh='fsaverage', surface=None, inflate=0., style='studio', style_kw=None, layout='grid', hemi=None, hemi_order='LR',
               cmap=None, vmin=None, vmax=None, center=None, symmetric=False, robust=False, norm=None, threshold=None, colors=None,
               boundaries=True, boundary_width=None, boundary_color=None, boundary_alpha=None, opacity=1., nan_color=None, wall_color=None, sulcal_shading=None, shading=None,
               pvalues=None, significant=None, alpha_level=.05, sig_style='outline', region_labels=None, subcortex='auto',
               colorbar=True, cbar_label=None, cbar_location='right', cbar_ticks=None, cbar_ticklabels=None, cbar_digits=None, cbar_length=.5, cbar_thickness=1.6,
               title=None, hemi_labels=False, view_labels=False, width_mm=89., height_mm=None, gap_mm=1.5, row_gap_mm=1.5, margin_mm=1.5, zoom=1., hemi_gap=None,
               font_size=6., background=None, transparent=False, dpi=600, supersample=2, detail=1., space='MNI152', depths=(.5,), interp='linear', save=None, _host=None) -> BrainFigure:
    """Plot region values, vertex values or a NIfTI volume on the cortex.

    values
        * vector in atlas order (``load_atlas(name).to_frame()`` shows it), or a
          dict / pandas Series keyed by region name;
        * NIfTI path or image: sampled at each vertex (``space``, ``depths``, ``interp``);
        * vertex data: ``{'L': ..., 'R': ...}``, ``(lh, rh)`` or one concatenated vector.
        * ``None`` draws the atlas itself in its own colours.
    atlas
        name or :class:`Atlas`. With vertex/volume data it only supplies the borders (``None`` = no borders).
    mesh, surface, inflate
        ``fsaverage | fsaverage6 | fsaverage5 | fslr32k | unc-<months>`` or ``(lh_file, rh_file)``;
        ``white | mid | pial | semi | inflated | very_inflated | sphere | flat``; ``inflate`` 0-1 blends to inflated.
    shading
        0 = exact colour-map colours, 1 = full lighting of the style.
    style
        ``studio | matte | blender | glass | holo | midnight`` (rendered) or ``flat | ink | blueprint`` (true vector paths).
        ``style_kw`` overrides any lighting number, e.g. ``dict(rim=.4, ao=.8, key_dir=(-.5, .6, .6))``.
    layout
        ``grid | row | column | lateral | medial | dorsal | ventral | full | all`` or nested lists such as
        ``[['L-lateral', 'both-dorsal'], [('R', (60, 20))]]`` with (azimuth, elevation) views.
    pvalues / significant, sig_style
        mark regions with P < ``alpha_level``: any of ``'outline'``, ``'star'``, ``'fade'`` joined by '+'. Not shown in HTML output.
    width_mm, dpi
        final physical size and resolution; each view is rendered at exactly that pixel size.
    """
    hemi = hemi_key(hemi); _check_sig_style(sig_style)
    st = get_style(style, **{**({} if shading is None else {'shading': shading}), **(style_kw or {})})
    for k, v in dict(border_color=boundary_color, border_alpha=boundary_alpha, nan=nan_color, wall=wall_color, background=background).items():
        if v is not None: st[k] = v
    if surface is None: surface = 'semi' if st['vector'] and not st['lines'] and str(mesh).startswith('fsaverage') else 'pial'
    S = load_surface(mesh, surface, inflate); flat = S.kind.startswith('flat')
    volume = values if _is_volume(values) else None; vert = None
    if volume is not None:
        if S.mesh == 'custom': raise ValueError('volume input needs a known mesh')
        vert = volume_to_surface(volume, S.mesh, space, depths, interp)
    elif values is not None: vert = _vertex_dict(values, S)
    A = load_atlas(atlas) if atlas is not None else None
    if A is None and vert is None: raise ValueError('give an atlas for region values')
    if vert is not None and colors is not None: raise ValueError('colors gives one colour per region; for vertex or volume data use cmap')
    lab = A.vertex_labels(S) if A is not None else {h: np.zeros(len(S[h].v), int) for h in 'LR'}
    n = len(A) if A is not None else 0; reg = None
    if vert is not None:
        if threshold: vert = {h: np.where(np.abs(x) >= threshold, x, np.nan) for h, x in vert.items()}
        if S.L.cortex is not None: vert = {h: np.where(S[h].cortex, vert[h], np.nan) for h in 'LR'}
        pool = np.concatenate([vert['L'], vert['R']])
    else: reg = _prep(values, A, hemi, hemi_order, threshold); pool = reg if hemi is None else reg[A.hemis == hemi]
    own = values is None or colors is not None
    if own: cols = region_colors(A, colors, st['nan']); NORM = CM = None; colorbar = False
    else:
        if _host is not None and _host.collect: raise _Measured(pool[np.isfinite(pool)])
        NORM, CM = make_scale(pool, cmap, norm, vmin, vmax, center, symmetric, robust)
    fn = (lambda x: CM(NORM(x))) if CM is not None else None
    lut = np.zeros((n + 1, 4))
    if vert is None: lut[1:] = np.c_[cols, np.ones(n)] if own else np.where(np.isfinite(reg)[:, None], CM(NORM(np.where(np.isfinite(reg), reg, NORM.vmin))), 0)
    sig, pv = _sig(pvalues, significant, alpha_level, A, hemi, hemi_order) if A is not None else (None, None)
    if sig is not None and 'fade' in sig_style:
        f = ~sig & (lut[1:, 3] > 0); lut[1:][f, :3] = .30 * lut[1:][f, :3] + .70 * np.array(to_rgb(st['nan']))
    parts = cortex_parts(S, lab, vert, hemi_gap); L = parse_layout(layout, hemi)
    if hemi in ('L', 'R'): parts = {hemi: parts[hemi]}
    bw = 0. if not boundaries or A is None else boundary_width
    if st['vector'] and vert is not None: raise ValueError(f'style {st["name"]!r} draws one path per region; use a rendered style (e.g. "matte") for vertex or volume data')
    if S.kind.split('+')[0] in ('inflated', 'very_inflated', 'sphere', 'semi', 'flat'):      # no gyri to model: strong light would only distort colours
        for k, m in (('ao', 'smooth_ao'), ('spec', 'smooth_spec')):
            if k not in (style_kw or {}): st[k] *= st[m]
    tiles, draw, titles = _render(parts, L, st, lut=lut, cmap_fn=fn, atlas=A, values=reg, sig=sig, sig_style=sig_style, border_w=bw, opacity=opacity, ss=supersample, detail=detail,
                                  region_labels=region_labels, sulc=None if sulcal_shading is None else sulcal_shading / max(st['sulc'], 1e-9), flat=flat)
    if sulcal_shading is None and S.kind.split('+')[0] in ('inflated', 'very_inflated', 'flat', 'sphere', 'semi'): st['sulc'] = {'semi': .3}.get(S.kind, .5)
    # deep grey matter of combined atlases (dk83, brainnetome) as an extra row
    sub_t = []
    if vert is None and A.subcortex and subcortex and np.isfinite(reg[~A.is_cortex]).any() or (own and A is not None and A.subcortex and subcortex and vert is None):
        sp = sub_parts(A.subcortex, {r['sub_index']: i + 1 for i, r in enumerate(A.table) if 'sub_index' in r}, only=None if own else set(np.flatnonzero(np.isfinite(reg)) + 1))
        sl = [[('L', 'lateral'), ('L', 'medial'), ('R', 'medial'), ('R', 'lateral')]]; sl = [[q for q in sl[0] if hemi is None or q[0] == hemi]]
        st_sub = {**st, 'sulc': 0}; sub_t, draw_sub, t2 = _render(sp, sl, st_sub, lut=lut, cmap_fn=fn, atlas=A, values=reg, sig=sig, sig_style=sig_style, border_w=bw, opacity=opacity, ss=supersample, detail=detail, region_labels=None, sulc=None)
        titles.update(t2)
    ids = {id(t) for r in sub_t for t in r}; d2 = lambda ax, t, p, d: (draw_sub if id(t) in ids else draw)(ax, t, p, d)
    cb = _cbar(colorbar and NORM is not None, cbar_location, cbar_label, NORM, CM, cbar_ticks, cbar_ticklabels, cbar_digits, cbar_length, cbar_thickness, threshold, st['nan'], font_size) if NORM is not None else None
    legend = None
    if own and A is not None and len({r['label'] for r in A.table}) <= 20 and colorbar is not None and vert is None:
        it = dict((r['label'], tuple(c)) for r, c in zip(A.table, cols)); nc = max(1, min(len(it), int((width_mm - 3) // (max(map(len, it)) * font_size * .175 + 4.5)))); legend = dict(items=list(it.items()), ncol=nc, h=np.ceil(len(it) / nc) * font_size / 72 / MM * 1.45)
    with mpl.rc_context(RC):
        fig, scale = compose(tiles + sub_t, st, width_mm=width_mm, height_mm=height_mm, dpi=dpi, title=title, colorbar=cb, hemi_labels=hemi_labels, view_labels=view_labels, font_size=font_size, gap_mm=gap_mm,
                             row_gap_mm=row_gap_mm, margin_mm=margin_mm, background=st['background'], draw_tile=d2, zoom=zoom, legend=legend, host=_host)
    _check_stars([t for r in tiles + sub_t for t in r], sig, sig_style, A, hemi)
    # data table
    if vert is None:
        hd = ['index', 'region', 'hemisphere', 'value', 'color_hex']; raw = _quiet(A.align, values, hemi, hemi_order) if values is not None else reg
        rows = [[i + 1, r['name'], r['hemi'], '' if not np.isfinite(raw[i]) else float(raw[i]), mpl.colors.to_hex(lut[i + 1, :3]) if lut[i + 1, 3] else ''] for i, r in enumerate(A.table)]
        if pv is not None: hd.append('P'); [r.append(float(p) if np.isfinite(p) else '') for r, p in zip(rows, pv)]
        if sig is not None: hd.append('significant'); [r.append(int(s)) for r, s in zip(rows, sig)]
    else:
        hd = ['hemisphere', 'vertex', 'value'] + (['region'] if A is not None else []); rows = []; nm = np.array([''] + (A.names if A is not None else []))
        for h in ('LR' if hemi is None else hemi): rows += [[h, i, float(x)] + ([nm[k]] if A is not None else []) for i, (x, k) in enumerate(zip(vert[h], lab[h])) if np.isfinite(x)]

    def html():
        from .interactive import plot_interactive
        return plot_interactive(values if vert is None else vert, atlas, mesh=mesh, surface=surface, inflate=inflate, cmap=CM, norm=NORM, hemi_order=hemi_order, hemi=hemi,
                                threshold=threshold, title=title, cbar_label=cbar_label, colors=colors, theme='dark' if sum(to_rgb(st['background'])) < 1.5 else 'light')
    out = BrainFigure(fig, rows, hd, dict(atlas=getattr(A, 'name', None), mesh=S.mesh, surface=S.kind, style=st['name'], titles=titles, mm_per_mm=scale, vmin=getattr(NORM, 'vmin', None), vmax=getattr(NORM, 'vmax', None)), dpi, transparent, html)
    out.tiles = [t for r in tiles + sub_t for t in r]; out.lut = lut
    if save:
        for p in ([save] if isinstance(save, (str, Path)) else save): out.save(p)
    return out


def sub_parts(name, remap=None, only=None, scalar=None):
    """Subcortical meshes as {'L': Part, 'R': Part}; midline structures go to both sides."""
    from .raster import vertex_normals
    d = _npz(str(DATA / 'subcortex' / f'{name}.npz')); A = load_atlas(name); v, f, lab, ao = d['v'].astype(float), d['f'], d['lab'].astype(int), d['ao'] / 255.
    new = np.zeros(len(A) + 1, int)
    for i in range(1, len(A) + 1): new[i] = i if remap is None else remap.get(i, 0)
    if only is not None: new = np.where(np.isin(new, list(only)), new, 0)
    N = vertex_normals(v, f); H = np.array(['', *A.hemis]); out = {}
    for h in 'LR':
        keep = (new[lab] > 0) & np.isin(H[lab], [h, 'B']); ix = np.cumsum(keep) - 1; ff = f[keep[f].all(1)]
        if len(ff): out[h] = Part(v[keep], ix[ff], N[keep], ao[keep], None, new[lab[keep]], None if scalar is None else scalar[keep], None, h)
    return out


def plot_subcortex(values=None, atlas='aseg', *, style='studio', style_kw=None, layout='row', hemi=None, hemi_order='LR', cortex=False, cortex_alpha=.12, show_missing=True,
                   cmap=None, vmin=None, vmax=None, center=None, symmetric=False, robust=False, norm=None, threshold=None, colors=None,
                   boundaries=True, boundary_width=None, boundary_color=None, boundary_alpha=None, opacity=1., nan_color=None,
                   pvalues=None, significant=None, alpha_level=.05, sig_style='outline', region_labels=None,
                   colorbar=True, cbar_label=None, cbar_location='right', cbar_ticks=None, cbar_ticklabels=None, cbar_digits=None, cbar_length=.6, cbar_thickness=1.6,
                   title=None, hemi_labels=False, view_labels=False, width_mm=89., height_mm=None, gap_mm=2., row_gap_mm=2., margin_mm=1.5, zoom=1., font_size=6.,
                   background=None, transparent=False, dpi=600, supersample=2, detail=1., space='MNI152', interp='linear', save=None) -> BrainFigure:
    """Plot deep grey matter, thalamic nuclei or cerebellar lobules.

    ``values`` is a vector in atlas order, a dict / Series by name, a NIfTI volume
    (sampled on the structure surfaces) or None (atlas colours). ``cortex=True``
    wraps the structures in a translucent fsaverage cortex.
    """
    hemi = hemi_key(hemi); _check_sig_style(sig_style); st = get_style(style, **(style_kw or {})); st['sulc'] = 0.
    for k, v in dict(border_color=boundary_color, border_alpha=boundary_alpha, nan=nan_color, background=background).items():
        if v is not None: st[k] = v
    A = load_atlas(atlas)
    if not A.subcortex or A.lh is not None: raise ValueError(f'{A.name} is not a subcortical atlas; use plot_brain')
    n = len(A); scalar = None; reg = None
    if _is_volume(values):
        d, aff = _load_img(values); q = _npz(str(DATA / 'subcortex' / f'{A.name}.npz'))['v'].astype(float)
        if _space(space) == 'MNI152': q = q @ M305_152[:3, :3].T + M305_152[:3, 3]
        scalar = _sample(d, aff, q, {'linear': 1, 'nearest': 0}[interp])
        if threshold: scalar = np.where(np.abs(scalar) >= threshold, scalar, np.nan)
        pool = scalar
    else: reg = pool = _prep(values, A, hemi, hemi_order, threshold)
    own = values is None or colors is not None; NORM = CM = None
    if scalar is not None and colors is not None: raise ValueError('colors gives one colour per region; for volume data use cmap')
    if own: cols = region_colors(A, colors, st['nan'])
    else: NORM, CM = make_scale(pool, cmap, norm, vmin, vmax, center, symmetric, robust)
    fn = (lambda x: CM(NORM(x))) if CM is not None else None; lut = np.zeros((n + 1, 4))
    if scalar is None: lut[1:] = np.c_[cols, np.ones(n)] if own else np.where(np.isfinite(reg)[:, None], CM(NORM(np.where(np.isfinite(reg), reg, NORM.vmin))), 0)
    sig, pv = _sig(pvalues, significant, alpha_level, A, hemi, hemi_order)
    if sig is not None and 'fade' in sig_style: f = ~sig & (lut[1:, 3] > 0); lut[1:][f, :3] = .3 * lut[1:][f, :3] + .7 * np.array(to_rgb(st['nan']))
    P = sub_parts(A.name, only=None if show_missing or own or scalar is not None else set(np.flatnonzero(np.isfinite(reg)) + 1), scalar=scalar)
    if hemi in ('L', 'R'): P = {h: p for h, p in P.items() if h == hemi}
    if not P: raise ValueError('no structure to draw: every value is missing')
    sh = None
    if cortex:
        if st['vector']: raise ValueError('cortex=True needs a rendered style')
        S = load_surface('fsaverage', 'pial'); sh = cortex_parts(S, {h: np.zeros(len(S[h].v), int) for h in 'LR'}, None, None)
    tiles, draw, titles = _render(P, parse_layout(layout, hemi, SUB_LAYOUTS), st, lut=lut, cmap_fn=fn, atlas=A, values=reg, sig=sig, sig_style=sig_style, border_w=(boundary_width if boundaries else 0.), opacity=opacity, ss=supersample,
                                  detail=detail, region_labels=region_labels, sulc=None, shell_parts=sh, shell_alpha=cortex_alpha)
    cb = _cbar(colorbar, cbar_location, cbar_label, NORM, CM, cbar_ticks, cbar_ticklabels, cbar_digits, cbar_length, cbar_thickness, threshold, st['nan'], font_size) if NORM is not None else None
    legend = None
    if own and len({r['label'] for r in A.table}) <= 30:
        it = dict((r['label'], tuple(c)) for r, c in zip(A.table, cols)); nc = max(1, min(len(it), int((width_mm - 3) // (max(map(len, it)) * font_size * .175 + 4.5)))); legend = dict(items=list(it.items()), ncol=nc, h=np.ceil(len(it) / nc) * font_size / 72 / MM * 1.45)
    with mpl.rc_context(RC):
        fig, scale = compose(tiles, st, width_mm=width_mm, height_mm=height_mm, dpi=dpi, title=title, colorbar=cb, hemi_labels=hemi_labels, view_labels=view_labels, font_size=font_size, gap_mm=gap_mm, row_gap_mm=row_gap_mm,
                             margin_mm=margin_mm, background=st['background'], draw_tile=draw, zoom=zoom, legend=legend)
    _check_stars([t for r in tiles for t in r], sig, sig_style, A, hemi)
    if scalar is None:
        hd = ['index', 'region', 'hemisphere', 'value', 'color_hex']; raw = _quiet(A.align, values, hemi, hemi_order) if values is not None else reg
        rows = [[i + 1, r['name'], r['hemi'], '' if not np.isfinite(raw[i]) else float(raw[i]), mpl.colors.to_hex(lut[i + 1, :3]) if lut[i + 1, 3] else ''] for i, r in enumerate(A.table)]
        if pv is not None: hd.append('P'); [r.append(float(p) if np.isfinite(p) else '') for r, p in zip(rows, pv)]
        if sig is not None: hd.append('significant'); [r.append(int(s)) for r, s in zip(rows, sig)]
    else:
        lab = _npz(str(DATA / 'subcortex' / f'{A.name}.npz'))['lab']; hd = ['vertex', 'region', 'value']; rows = [[i, A.names[l - 1], float(x)] for i, (l, x) in enumerate(zip(lab, scalar)) if np.isfinite(x)]

    def html():
        from .interactive import plot_interactive_subcortex
        if scalar is not None: raise ValueError('interactive export of subcortical volumes is not available; pass region values')
        return plot_interactive_subcortex(values, atlas, cmap=CM, norm=NORM, hemi=hemi, hemi_order=hemi_order, title=title, cbar_label=cbar_label, colors=colors, threshold=threshold,
                                          cortex=cortex, theme='dark' if sum(to_rgb(st['background'])) < 1.5 else 'light')
    out = BrainFigure(fig, rows, hd, dict(atlas=A.name, style=st['name'], titles=titles, vmin=getattr(NORM, 'vmin', None), vmax=getattr(NORM, 'vmax', None)), dpi, transparent, html); out.tiles = [t for r in tiles for t in r]; out.lut = lut
    if save:
        for p in ([save] if isinstance(save, (str, Path)) else save): out.save(p)
    return out
