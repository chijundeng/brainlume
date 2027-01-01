"""Moving data between volumes, meshes and parcels."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .surfaces import N_FSAVERAGE, canonical_mesh, fsaverage_arrays, fslr_arrays, load_surface

# fsaverage (MNI305) -> MNI152, FreeSurfer CoordinateSystems wiki, section 8b
M305_152 = np.array([[.9975, -.0073, .0176, -.0429], [.0146, 1.0009, -.0024, 1.5496], [-.0130, -.0093, .9971, 1.1840], [0, 0, 0, 1]])


def _load_img(img):
    import nibabel as nib
    import os
    img = nib.load(os.path.expanduser(str(img))) if not hasattr(img, 'affine') else img
    d = np.asanyarray(img.dataobj, dtype=float)
    d = np.squeeze(d)
    if d.ndim != 3: raise ValueError(f'expected one 3D volume, got shape {d.shape}; pick a frame first')
    return d, img.affine


def _sample(d, aff, xyz, order):
    """Sample a volume at RAS mm. Outside the field of view -> NaN; NaN voxels are ignored in the interpolation."""
    ijk = np.linalg.solve(aff, np.c_[xyz, np.ones(len(xyz))].T)[:3]
    inside = np.all([(ijk[k] >= -.5) & (ijk[k] <= d.shape[k] - .5) for k in range(3)], 0)
    if order == 0:
        out = ndi.map_coordinates(d, ijk, order=0, mode='nearest')
    else:
        ok = np.isfinite(d)
        num = ndi.map_coordinates(np.where(ok, d, 0), ijk, order=1, mode='nearest')
        w = np.ones(len(xyz)) if ok.all() else ndi.map_coordinates(ok.astype(float), ijk, order=1, mode='nearest')
        out = np.where(w > .5, num / np.maximum(w, 1e-9), np.nan)
    out[~inside] = np.nan
    return out


def _depth_points(space, h, depths):
    """RAS points at which a volume in ``space`` is read, one (N, 3) array per depth."""
    d = fsaverage_arrays(); w, p = d[f'{h}_white'].astype(float), d[f'{h}_pial'].astype(float)
    if space == 'MNI305':
        return [w + t * (p - w) for t in depths]
    m = d[f'{h}_mni152'].astype(float)           # Registration Fusion coordinate of each vertex
    # step from mid-cortex to the requested depth, rotated/scaled into MNI152
    return [m + (t - .5) * ((p - w) @ M305_152[:3, :3].T) for t in depths]


def _space(s):
    k = str(s).lower().replace('_', '').replace('-', '')
    if k in ('mni305', 'fsaverage', 'talairachxfm'): return 'MNI305'
    if k.startswith('mni152') or k in ('mni', 'fslmni152', 'spm'): return 'MNI152'
    if k == 'native': return 'native'
    raise ValueError("space is 'MNI152', 'fsaverage' (MNI305) or 'native' (the volume shares the surface's own coordinates)")


def volume_to_surface(img, mesh='fsaverage', space='MNI152', depths=(.5,), interp='linear', reduce='mean'):
    """Sample a statistical volume on the cortex: {'L': values, 'R': values}.

    MNI152 volumes use Registration Fusion (RF-ANTs; Wu et al. 2018), i.e. the
    average nonlinear MNI152 -> fsaverage correspondence, not a plain overlay of
    fsaverage coordinates. ``depths``: 0 = white surface, 1 = pial.
    """
    d, aff = _load_img(img); space = _space(space); order = {'linear': 1, 'nearest': 0}[interp]
    m = canonical_mesh(mesh); red = {'mean': np.nanmean, 'max': lambda x, axis: np.take_along_axis(x, np.nanargmax(np.abs(np.nan_to_num(x)), axis)[None], axis)[0],
                                     'median': np.nanmedian}[reduce]
    out = {}
    for h, H in (('lh', 'L'), ('rh', 'R')):
        if space == 'native':
            w, p = load_surface(m, 'white', ao=False)[H].v, load_surface(m, 'pial', ao=False)[H].v
            if m.startswith('unc'):
                from .surfaces import _unc_arrays
                o = _unc_arrays(m[4:])['origin']; w, p = w + o, p + o
            pts = [w + t * (p - w) for t in depths]
        else: pts = _depth_points(space, h, depths)
        x = np.stack([_sample(d, aff, q, order) for q in pts])
        with np.errstate(all='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore'); x = red(x, axis=0)
        if space != 'native': x = np.where(fsaverage_arrays()[f'{h}_cortex'], x, np.nan)
        out[H] = x
    if space == 'native' or m == 'fsaverage' or m.startswith('unc'): return out
    if m in N_FSAVERAGE: return {H: x[:N_FSAVERAGE[m]] for H, x in out.items()}
    return surface_to_surface(out, 'fsaverage', m)


def volume_labels_to_surface(img, space='MNI152', depths=(.1, .3, .5, .7, .9), fill=3.0, exclude=()):
    """Label volume -> label per fsaverage vertex: majority vote through the cortical ribbon."""
    d, aff = _load_img(img); space = _space(space); d = np.nan_to_num(np.rint(d)); d[np.isin(d, list(exclude))] = 0; D = fsaverage_arrays(); out = {}
    for h, H in (('lh', 'L'), ('rh', 'R')):
        x = np.stack([np.nan_to_num(_sample(d, aff, q, 0)) for q in _depth_points(space, h, depths)]).astype(int)
        votes = np.stack([((x == x[k]) & (x[k] > 0)).sum(0) for k in range(len(x))])
        lab = np.take_along_axis(x, votes.argmax(0)[None], 0)[0]; lab[votes.max(0) == 0] = 0
        cortex = D[f'{h}_cortex']; lab[~cortex] = 0
        if fill:
            s = D[f'{h}_sphere']; have = lab > 0; need = cortex & ~have
            if have.any() and need.any():
                dist, i = cKDTree(s[have]).query(s[need]); y = lab[have][i]; y[dist > fill] = 0; lab[need] = y
        out[H] = lab
    return out


@lru_cache(maxsize=8)
def _weights(src, dst, h):
    """Barycentric weights taking data from sphere ``src`` to the vertices of ``dst``."""
    def sph(m):
        if m == 'fslr32k': d = fslr_arrays(); return d[f'{h}_sphere'].astype(float), d[f'{h}_faces']
        d = fsaverage_arrays(); m = 'fsaverage' if m.startswith('unc') else m; n = N_FSAVERAGE[m]
        return d[f'{h}_sphere'][:n].astype(float), d[f'{h}_' + {'fsaverage': 'faces', 'fsaverage6': 'faces6', 'fsaverage5': 'faces5'}[m]]
    (v, f), (q, _) = sph(src), sph(dst)
    v = v / np.linalg.norm(v, axis=1, keepdims=True); q = q / np.linalg.norm(q, axis=1, keepdims=True)
    c = v[f].mean(1); c /= np.linalg.norm(c, axis=1, keepdims=True)
    _, cand = cKDTree(c).query(q, k=12)
    best = np.full(len(q), -np.inf); idx = np.zeros((len(q), 3), int); w = np.zeros((len(q), 3))
    for k in range(cand.shape[1]):
        t = f[cand[:, k]]; A, B, C = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        n = np.cross(B - A, C - A)
        s = np.einsum('ij,ij->i', A, n) / np.einsum('ij,ij->i', q, n); P = q * s[:, None]
        den = np.einsum('ij,ij->i', n, n)
        b = np.stack([np.einsum('ij,ij->i', np.cross(C - B, P - B), n) / den, np.einsum('ij,ij->i', np.cross(A - C, P - C), n) / den], 1)
        b = np.c_[b, 1 - b.sum(1)]; m = b.min(1); up = m > best
        best[up] = m[up]; idx[up] = t[up]; w[up] = b[up]
    w = np.clip(w, 0, None); w /= w.sum(1, keepdims=True)
    return idx, w


def surface_to_surface(data, src, dst, kind='metric'):
    """Resample vertex data between fsaverage*, fslr32k and UNC meshes through the registered sphere.

    ``kind='label'`` keeps labels intact (label with the largest barycentric weight).
    """
    src, dst = canonical_mesh(src), canonical_mesh(dst); out = {}
    for h, H in (('lh', 'L'), ('rh', 'R')):
        x = np.asarray(data[H]); idx, w = _weights(src, dst, h)
        n = 32492 if src == 'fslr32k' else N_FSAVERAGE.get(src, 163842)
        if len(x) != n: raise ValueError(f'data has {len(x)} vertices, but {src} has {n}')
        if kind == 'label':
            y = x[idx]; s = np.stack([(w * (y == y[:, [k]])).sum(1) for k in range(3)], 1)
            out[H] = y[np.arange(len(y)), s.argmax(1)]
        else:
            y = x[idx].astype(float); ok = np.isfinite(y); ww = np.where(ok, w, 0).sum(1)
            out[H] = np.where(ww > .5, np.where(ok, w * np.nan_to_num(y), 0).sum(1) / np.maximum(ww, 1e-9), np.nan)
    return out


def parcellate(data, atlas, mesh='fsaverage', reduce='mean'):
    """Summarise vertex data ({'L','R'}) or an MNI152 volume per region, in atlas order."""
    from .atlases import load_atlas
    a = load_atlas(atlas)
    if not isinstance(data, dict): data = volume_to_surface(data, mesh)
    lab = a.vertex_labels(load_surface(mesh, 'white', ao=False)); fn = {'mean': np.mean, 'median': np.median, 'max': np.max, 'min': np.min, 'std': np.std}[reduce]
    out = np.full(len(a), np.nan)
    for i, r in enumerate(a.table):
        if r['hemi'] not in 'LR' or r.get('structure', 'cortex') != 'cortex': continue
        x = np.asarray(data[r['hemi']], float)[lab[r['hemi']] == i + 1]; x = x[np.isfinite(x)]
        if len(x): out[i] = fn(x)
    return out
