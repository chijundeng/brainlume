"""Surface meshes: fsaverage family, fs_LR 32k, UNC infant 4D atlas, and your own files."""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from .raster import ambient_occlusion, vertex_normals

DATA = Path(__file__).parent / 'data'
KINDS = ('white', 'mid', 'pial', 'semi', 'inflated', 'very_inflated', 'sphere', 'flat')
UNC_AGES = ('01', '03', '06', '09', '12', '18', '24', '36', '48', '60', '72')
N_FSAVERAGE = {'fsaverage': 163842, 'fsaverage6': 40962, 'fsaverage5': 10242}


def cache_dir():
    d = Path(os.environ.get('ENCELUX_CACHE', Path.home() / '.cache' / 'encelux'))
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class Mesh:
    """One triangle mesh in RAS millimetres with its shading fields."""
    v: np.ndarray
    f: np.ndarray
    ao: np.ndarray | None = None
    sulc: np.ndarray | None = None
    cortex: np.ndarray | None = None
    normals: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        if self.normals is None:
            self.normals = vertex_normals(np.nan_to_num(self.v), self.f)


@dataclass
class Surface:
    """Left and right hemisphere meshes. ``mesh`` decides how atlases are mapped."""
    mesh: str
    kind: str
    L: Mesh
    R: Mesh

    def __getitem__(self, h):
        return getattr(self, h)

    @property
    def n(self):
        return len(self.L.v), len(self.R.v)

    @property
    def key(self):
        return (self.mesh, self.kind, len(self.L.v), float(np.nansum(np.abs(self.L.v[::97]))))


@lru_cache(maxsize=4)
def _npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


@lru_cache(maxsize=1)
def fsaverage_arrays():
    return {k: v for h in ('lh', 'rh') for k, v in _npz(str(DATA / f'surfaces/fsaverage_{h}.npz')).items()}


def fslr_arrays():
    return _npz(str(DATA / 'surfaces/fslr32k.npz'))


def unc_path(age):
    return cache_dir() / 'unc' / f'unc-{age}.npz'


def _unc_arrays(age):
    p = unc_path(age)
    if not p.exists():
        raise FileNotFoundError(
            f'UNC infant surface for {int(age)} months is not imported yet. Run once:\n'
            f'    encelux import-unc /path/to/UNC-Infant-Cortical-Surface-Atlas_V1.11')
    return _npz(str(p))


def cached_ao(v, f, n_dirs=96, size=700):
    h = hashlib.sha1(np.ascontiguousarray(v, np.float32).tobytes() + np.ascontiguousarray(f, np.int32).tobytes()
                     + f'{n_dirs},{size}'.encode()).hexdigest()[:20]
    p = cache_dir() / 'ao' / f'{h}.npy'
    if p.exists():
        return np.load(p) / 255.
    ao = ambient_occlusion(v, f, n_dirs, size)
    p.parent.mkdir(exist_ok=True)
    np.save(p, np.rint(255 * ao).astype(np.uint8))
    return ao


def canonical_mesh(name):
    s = str(name).lower().replace('_', '-')
    if s in ('fsaverage', 'fsaverage7', 'fs164k'): return 'fsaverage'
    if s in ('fsaverage5', 'fs5', 'fsa5'): return 'fsaverage5'
    if s in ('fsaverage6', 'fs6', 'fsa6'): return 'fsaverage6'
    if s in ('fslr32k', 'fslr', 'fs-lr-32k', 'fs-lr', 'conte69'): return 'fslr32k'
    m = re.fullmatch(r'unc-?0*(\d+)(m|mo|months)?', s)
    if m:
        a = m.group(1).zfill(2)
        if a not in UNC_AGES:
            raise ValueError(f'UNC atlas ages (months): {", ".join(str(int(x)) for x in UNC_AGES)}; got {name!r}')
        return f'unc-{a}'
    raise ValueError(f"unknown mesh {name!r}; use fsaverage, fsaverage6, fsaverage5, fslr32k, unc-<months>, or a pair of surface files")


def _read_surf(p):
    p = str(p)
    if p.endswith('.vtk'):
        from .unc import read_vtk
        d = read_vtk(p); return d['v'], d['f']
    import nibabel as nib
    if '.gii' in p:
        return nib.load(p).agg_data(('pointset', 'triangle'))
    return nib.freesurfer.read_geometry(p)[:2]


def _same_triangles(mesh, h, f):
    """True if ``f`` has the triangles of the named mesh, whatever their order. Equal vertex counts are not enough: fs_LR 164k also has 163,842."""
    d = fslr_arrays() if mesh == 'fslr32k' else fsaverage_arrays(); g = d[f'{h}_' + {'fsaverage5': 'faces5', 'fsaverage6': 'faces6'}.get(mesh, 'faces')]
    if len(f) != len(g): return False
    a, b = np.sort(np.asarray(f, np.int64), 1), np.sort(g.astype(np.int64), 1)
    return np.array_equal(a[np.lexsort(a.T)], b[np.lexsort(b.T)])


def load_surface(mesh='fsaverage', kind='pial', inflate=0.0, ao=True):
    """Load a surface.

    mesh : 'fsaverage' | 'fsaverage6' | 'fsaverage5' | 'fslr32k' | 'unc-<months>'
        or a ``(left_file, right_file)`` pair (FreeSurfer, GIFTI or VTK).
    kind : white, mid, pial, semi, inflated, very_inflated, sphere, flat
    inflate : 0-1, blends ``kind`` towards the inflated surface.
    """
    if isinstance(mesh, Surface):
        return mesh
    if isinstance(mesh, (tuple, list)):
        ms = []
        for p in mesh:
            v, f = _read_surf(p)
            v = np.asarray(v, float); f = np.asarray(f, np.int32)
            if np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() < 0: f = f[:, ::-1]
            ms.append(Mesh(v, f, cached_ao(v, f) if ao else None))
        n = len(ms[0].v)
        base = {163842: 'fsaverage', 40962: 'fsaverage6', 10242: 'fsaverage5', 32492: 'fslr32k'}.get(n, 'custom')
        if base != 'custom' and not all(_same_triangles(base, h, m.f) for h, m in zip(('lh', 'rh'), ms)): base = 'custom'
        return Surface(base, 'custom:' + os.path.basename(str(mesh[0])), *ms)
    return _load(canonical_mesh(mesh), kind, round(float(inflate), 3), ao)


@lru_cache(maxsize=12)
def _load(mesh, kind, inflate, ao):
    if kind not in KINDS:
        raise ValueError(f'unknown surface kind {kind!r}; use one of {", ".join(KINDS)}')
    if mesh.startswith('fsaverage'): d, n = fsaverage_arrays(), N_FSAVERAGE[mesh]
    elif mesh == 'fslr32k': d, n = fslr_arrays(), 32492
    else: d, n = _unc_arrays(mesh[4:]), 163842
    fkey = {'fsaverage5': 'faces5', 'fsaverage6': 'faces6'}.get(mesh, 'faces')

    def get(h, k):
        if k == 'mid' and f'{h}_mid' not in d: return (d[f'{h}_white'] + d[f'{h}_pial']) / 2
        if k == 'sphere' and mesh.startswith('unc'): return fsaverage_arrays()[f'{h}_sphere']
        if f'{h}_{k}' not in d:
            have = sorted({x[3:] for x in d if x.startswith('lh_') and x[3:] in KINDS} | {'mid'})
            raise ValueError(f'{mesh} has no {k!r} surface; available: {", ".join(have)}')
        return d[f'{h}_{k}']

    out = []
    for h in ('lh', 'rh'):
        v = np.asarray(get(h, kind)[:n], float)
        f = d[f'{h}_{fkey}'].astype(np.int64)
        if kind == 'flat':
            f = f[np.isfinite(v[f]).all((1, 2))]
            if n < 163842:       # coarse triangles can span the cuts, which are one fine vertex wide
                e = np.stack([np.linalg.norm(v[f[:, i]] - v[f[:, (i + 1) % 3]], axis=1) for i in range(3)]).max(0); f = f[e < 4 * np.median(e)]
            # rotate the patch so that anterior/superior follow the lateral view as closely as possible
            ref = d[f'{h}_inflated'][:n]
            ok = np.isfinite(v[:, 0])
            tgt = np.c_[(-1 if h == 'lh' else 1) * ref[ok, 1], ref[ok, 2]]; tgt = tgt - tgt.mean(0)
            q = v[ok, :2] - v[ok, :2].mean(0)
            U, _, Vt = np.linalg.svd(tgt.T @ q); Q = U @ Vt
            xy = np.full((n, 2), np.nan); xy[ok] = q @ Q.T
            v = np.c_[np.zeros(n), (-1 if h == 'lh' else 1) * xy[:, 0], xy[:, 1]]
            v[~ok] = np.nan
            # one side of the sheet must face the lateral camera
            nx = vertex_normals(np.nan_to_num(v), f)[:, 0]
            if np.sign(np.median(nx[ok])) != (-1 if h == 'lh' else 1): f = f[:, ::-1]
        elif inflate:
            u = np.asarray(get(h, 'inflated')[:n], float)
            v = (1 - inflate) * v + inflate * (u - u.mean(0) + v.mean(0))
        a = None
        if ao and kind not in ('flat', 'sphere'):
            key = f'{h}_ao_{kind}'
            if not inflate and key in d and len(d[key]) >= n: a = d[key][:n] / 255.
            elif inflate and key in d and f'{h}_ao_inflated' in d:
                a = ((1 - inflate) * d[key][:n] + inflate * d[f'{h}_ao_inflated'][:n]) / 255.
            else: a = cached_ao(v, f)
        s = d.get(f'{h}_sulc')
        c = d.get(f'{h}_cortex')
        out.append(Mesh(v, f, a, None if s is None else s[:n].astype(float), None if c is None else c[:n]))
    return Surface(mesh, kind if not inflate else f'{kind}+{inflate}', *out)
