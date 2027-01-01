"""Atlases: region order, names, colours and the vertex -> region map."""
from __future__ import annotations

import difflib
import json
import re
import warnings
from functools import lru_cache

import numpy as np

from .surfaces import DATA, N_FSAVERAGE, UNC_AGES, Surface, _npz, _unc_arrays, unc_path
from .unc import UNC_ATLASES

ALIASES = {'desikan': 'dk', 'aparc': 'dk', 'dk68': 'dk', 'desikankilliany': 'dk', 'glasser': 'hcpmmp', 'glasser360': 'hcpmmp', 'hcp': 'hcpmmp', 'mmp': 'hcpmmp',
           'hcpmmp1': 'hcpmmp', 'bn246': 'brainnetome', 'bna': 'brainnetome', 'bn': 'brainnetome', 'bna246': 'brainnetome', 'brainnetome246': 'brainnetome',
           'a2009s': 'destrieux', 'aparca2009s': 'destrieux', 'yeo': 'yeo7', 'dkt': None}
SIDE = {'l': 'L', 'lh': 'L', 'left': 'L', 'r': 'R', 'rh': 'R', 'right': 'R'}


def hemi_key(h):
    """'L', 'R' or None (both) from any common spelling; anything else raises."""
    if h is None or str(h).lower() in ('both', 'b', 'lr'): return None
    if str(h).lower() not in SIDE: raise ValueError(f"hemi is 'L', 'R' or None (both), not {h!r}")
    return SIDE[str(h).lower()]


def split_hemi(name):
    """'ctx-lh-bankssts', 'L_bankssts', 'bankssts_L', 'Left-Caudate' -> (hemi or None, bare name)."""
    s = re.sub(r'^ctx[-_.]', '', str(name).strip(), flags=re.I)
    s = re.sub(r'^\d+Networks_', '', s)
    m = re.match(r'^(lh|rh|left|right|l|r)[-_. ]+(.+)$', s, re.I)
    if m: return SIDE[m.group(1).lower()], m.group(2)
    m = re.match(r'^(.+?)[-_. ]+(lh|rh|left|right|l|r)$', s, re.I)
    if m: return SIDE[m.group(2).lower()], m.group(1)
    return None, s


def _bare(s):
    s = re.sub(r'[^a-z0-9]', '', s.lower())
    s = re.sub(r'(proper|area|roi)$', '', s)
    return s


def _row_order(keys):
    """Order of integer-keyed values: by key if the keys are 0..n-1 or 1..n in any order, by position if they increase (a filtered table)."""
    k = np.asarray(keys, int); n = len(k); o = np.argsort(k, kind='stable')
    if n and np.array_equal(k[o] - k.min(), np.arange(n)) and k.min() in (0, 1): return o
    if (np.diff(k) > 0).all() or (n % 2 == 0 and (k[:n // 2] == k[n // 2:]).all() and (np.diff(k[:n // 2]) > 0).all()): return np.arange(n)      # the second case is two hemispheres stacked
    raise ValueError('the values have shuffled integer keys, so their region order is unclear; use region names as the index or pass a plain vector in atlas order')


class Atlas:
    """A parcellation.

    ``table`` lists regions in the order in which value vectors are read.
    Vertex labels are 1-based positions in that table; 0 means "no region"
    (medial wall / unknown).
    """

    def __init__(self, name, table, lh=None, rh=None, desc='', cite='', native=None, subcortex=None, mesh='fsaverage', bundled=False):
        self.bundled = bundled         # a user atlas may share a name with a bundled one
        self.name, self.table, self.desc, self.cite = name, table, desc, cite
        self.lh, self.rh = lh, rh
        self.native, self.subcortex, self.mesh = native, subcortex, mesh

    def __len__(self): return len(self.table)
    def __repr__(self): return f'<Atlas {self.name}: {len(self)} regions. {self.desc}>'

    @property
    def names(self): return [r['name'] for r in self.table]
    @property
    def hemis(self): return np.array([r['hemi'] for r in self.table])
    @property
    def is_cortex(self): return np.array([r.get('structure', 'cortex') == 'cortex' for r in self.table])
    @property
    def colors(self): return np.array([r['rgb'] for r in self.table], float) / 255

    def to_frame(self):
        import pandas as pd
        d = pd.DataFrame([{k: v for k, v in r.items() if k not in ('rgb', 'sub_index')} for r in self.table])
        d.insert(0, 'index', np.arange(1, len(d) + 1))
        return d

    # ---- vertices ---------------------------------------------------------
    def vertex_labels(self, surface: Surface):
        """{'L': labels, 'R': labels} on the vertices of ``surface``."""
        m = surface.mesh
        if self.lh is None:
            raise ValueError(f'{self.name} is a subcortical atlas; use plot_subcortex')
        if self.mesh != 'fsaverage':
            if tuple(map(len, (self.lh, self.rh))) == surface.n and (self.mesh == m or self.mesh == 'custom'):
                return {'L': self.lh, 'R': self.rh}
            if self.mesh == 'unc' and m.startswith('unc'):
                return {'L': self.lh, 'R': self.rh}
            if self.mesh == 'unc' and m in N_FSAVERAGE:      # same vertices by construction
                return {'L': self.lh[:surface.n[0]], 'R': self.rh[:surface.n[1]]}
            if self.mesh == 'custom':
                raise ValueError(f'{self.name} has {len(self.lh)}/{len(self.rh)} vertices, the surface has {surface.n[0]}/{surface.n[1]}')
            from .mapping import surface_to_surface
            return surface_to_surface({'L': self.lh, 'R': self.rh}, self.mesh, m, kind='label')
        if m in N_FSAVERAGE:
            n = N_FSAVERAGE[m]; return {'L': self.lh[:n], 'R': self.rh[:n]}
        if m.startswith('unc'):
            if self.native:
                return _unc_native(self.name, m[4:])
            return {'L': self.lh, 'R': self.rh}
        if m == 'fslr32k':
            return _to_fslr(self.name) if self.bundled else _resample_fslr(self)
        raise ValueError(f'no known correspondence between {self.name} and a custom mesh with {surface.n} vertices; '
                         'build one with Atlas.from_annot or Atlas.from_arrays')

    # ---- values -----------------------------------------------------------
    def align(self, values, hemi=None, hemi_order='LR'):
        """Return one float per region in table order (NaN = no value).

        ``values`` may be a vector in atlas order or anything keyed by region
        name (dict, pandas Series). Wrong lengths and unknown names raise.
        """
        n = len(self); hemi = hemi_key(hemi)
        if hasattr(values, 'columns'):
            if len(values.columns) != 1: raise ValueError(f'got a table with {len(values.columns)} columns; pass one of them, e.g. df.set_index("region")["value"]')
            values = values.iloc[:, 0]
        if hasattr(values, 'items'):
            keys = list(values.keys())
            if len(keys) and not all(isinstance(k, (int, np.integer)) for k in keys):
                if len(set(keys)) < len(keys): raise ValueError(f'region names occur more than once: {sorted({str(k) for k in keys if keys.count(k) > 1})[:5]}')
                return self._by_name(dict(values.items()), hemi)
            values = np.asarray(list(values.values()) if isinstance(values, dict) else values, float)[_row_order(keys)]
        x = np.asarray(values, float).squeeze()
        if x.ndim != 1: raise ValueError(f'expected a vector, got shape {np.shape(values)}')
        out = np.full(n, np.nan); H = self.hemis; C = self.is_cortex
        if hemi in ('L', 'R') and len(x) == (H == hemi).sum(): sel = np.flatnonzero(H == hemi)
        elif hemi in ('L', 'R') and len(x) == ((H == hemi) & C).sum(): sel = np.flatnonzero((H == hemi) & C)
        elif len(x) == n: sel = np.arange(n)
        elif len(x) == C.sum() and C[:len(x)].all(): sel = np.arange(len(x))
        else:
            tip = ''
            if len(x) * 2 == n: tip = " For one hemisphere pass hemi='L' or hemi='R'."
            elif self.name == 'dk' and len(x) in (70, 72): tip = " Remove 'unknown' and 'corpuscallosum' first, or pass a dict of names."
            elif self.name == 'dk' and len(x) in (82, 83): tip = " Use atlas='dk83' for cortex + subcortex."
            raise ValueError(f'atlas {self.name!r} has {n} regions but {len(x)} values were given.{tip} See atlas.to_frame() for the order.')
        if hemi_order.upper() == 'RL':
            iL, iR = np.flatnonzero(H == 'L'), np.flatnonzero(H == 'R')
            if len(sel) != n or len(iL) != len(iR) or not np.array_equal(iL, np.arange(len(iL))):
                raise ValueError("hemi_order='RL' needs a full vector and an atlas stored as LH block + RH block")
            sel = np.concatenate([iR, iL])
        elif hemi_order.upper() != 'LR': raise ValueError("hemi_order is 'LR' or 'RL'")
        out[sel] = x
        return out

    def _by_name(self, d, hemi):
        lut = {(r['hemi'], _bare(r['label'])): i for i, r in enumerate(self.table)}
        if len(lut) != len(self): raise ValueError(f'{self.name} has duplicate names; pass a vector')
        out = np.full(len(self), np.nan); bad = []; seen = {}
        for k, v in d.items():
            h, s = split_hemi(k); cands = [h] if h else ([hemi] if hemi in ('L', 'R') else ['B'])
            i = next((lut[(c, _bare(s))] for c in cands if (c, _bare(s)) in lut), None)
            if i is None: i = lut.get(('B', _bare(s)))
            if i is None and h: i = lut.get(('B', _bare(str(k))))
            if i is None: bad.append(k); continue
            if i in seen: raise ValueError(f'{k!r} and {seen[i]!r} both name region {self.names[i]}')
            seen[i] = k; out[i] = v
        if bad:
            near = {b: difflib.get_close_matches(str(b), self.names, 2, .5) for b in bad[:5]}
            raise KeyError(f'{len(bad)} name(s) not in atlas {self.name}: ' + '; '.join(f'{b!r} (did you mean {", ".join(v) or "a hemisphere prefix such as L_"}?)' for b, v in near.items()))
        miss = np.isnan(out).sum() - sum(1 for v in d.values() if v != v)
        if miss: warnings.warn(f'{miss} of {len(self)} {self.name} regions have no value and are drawn in nan_color', stacklevel=3)
        return out

    # ---- constructors -----------------------------------------------------
    @classmethod
    def from_arrays(cls, lh, rh, names=None, rgb=None, name='custom', mesh=None):
        """Integer label per vertex. Region order = sorted ids of LH, then of RH; 0 and negatives = none.

        If the same id occurs in both hemispheres it becomes two regions.
        163,842 labels per side are read as fsaverage. The fs_LR 164k mesh has the same number of vertices but
        another order: resample such labels to fs_LR 32k or fsaverage first.
        """
        lh, rh = np.asarray(lh).astype(int), np.asarray(rh).astype(int)
        t = []; L = []
        for H, x in (('L', lh), ('R', rh)):
            o = np.zeros(len(x), int)
            for u in np.unique(x[x > 0]):
                s = str(names[u]) if names is not None else str(u)
                s = split_hemi(s)[1]
                c = rgb[u] if rgb is not None else _hue(s)
                t.append(dict(label=s, hemi=H, name=f'{H}_{s}', rgb=[int(q) for q in c], id=int(u))); o[x == u] = len(t)
            L.append(o)
        if mesh is None: mesh = {163842: 'fsaverage', 32492: 'fslr32k'}.get(len(lh), 'custom')
        return cls(name, t, *L, mesh=mesh, desc='user atlas')

    @classmethod
    def from_annot(cls, lh, rh, name='custom', mesh=None):
        """FreeSurfer .annot or GIFTI .label.gii pair. Medial wall / unknown entries are ignored."""
        skip = re.compile(r'^(unknown.*|corpuscallosum|\?\?\?|.*medial.?wall.*|background.*)$', re.I)
        lab, t = [], []
        for H, p in (('L', lh), ('R', rh)):
            if '.gii' in str(p):
                import nibabel as nib
                g = nib.load(str(p)); l = np.asarray(g.agg_data()).astype(int); e = {q.key: (q.label, q.rgba) for q in g.labeltable.labels}
                e = {k: (s, [255 * c for c in (rgba or (0.6,) * 3)[:3]]) for k, (s, rgba) in e.items()}
            else:
                from nibabel.freesurfer import read_annot
                l, c, nm = read_annot(str(p)); e = {i: (s.decode().strip(), c[i, :3]) for i, s in enumerate(nm)}
            o = np.zeros(len(l), int)
            for k, (s, c) in e.items():
                if skip.match(s) or not (l == k).any(): continue
                b = split_hemi(s)[1]; t.append(dict(label=b, hemi=H, name=f'{H}_{b}', rgb=[int(q) for q in c])); o[l == k] = len(t)
            lab.append(o)
        if mesh is None: mesh = {163842: 'fsaverage', 32492: 'fslr32k'}.get(len(lab[0]), 'custom')
        return cls(name, t, *lab, mesh=mesh, desc='user atlas')

    @classmethod
    def from_volume(cls, img, names=None, name='custom', space='MNI152', min_vertices=20, fill=3.0,
                    exclude=r'cereb|vermis|thal|caud|putam|pallid|accum|amygd|hippocampus(?!.*para)|brain.?stem|ventricle|^VTA|^SN_|^Red_N|^LC_|^Raphe'):
        """Project a label NIfTI onto fsaverage. ``names``: {id: name}.

        ``fill`` (mm on the sphere) closes small unlabelled gaps from the nearest
        labelled vertex; the medial wall always stays empty. Names matching
        ``exclude`` (deep grey matter, cerebellum) are not projected to cortex.
        """
        from .mapping import volume_labels_to_surface
        skip = [k for k, s in (names or {}).items() if exclude and re.search(exclude, str(s), re.I)]
        lab = volume_labels_to_surface(img, space=space, fill=fill, exclude=skip)
        for h in 'LR':
            u, k = np.unique(lab[h], return_counts=True)
            lab[h][np.isin(lab[h], u[k < min_vertices])] = 0
        ids = set(np.unique(lab['L'])) | set(np.unique(lab['R']))
        a = cls.from_arrays(lab['L'], lab['R'], names if names is not None else {i: str(i) for i in ids}, name=name, mesh='fsaverage')
        a.desc = 'projected from a label volume'
        # a bilateral atlas id mostly lives in one hemisphere; drop spill-over across the midline
        by = {}
        for i, r in enumerate(a.table): by.setdefault(r['id'], []).append(i)
        drop = set()
        for i in by.values():
            if len(i) == 2:
                n = [((a.lh if a.table[j]['hemi'] == 'L' else a.rh) == j + 1).sum() for j in i]
                if min(n) < .15 * max(n): drop.add(i[int(np.argmin(n))])
        if drop:
            keep = [i for i in range(len(a)) if i not in drop]; re_ = np.zeros(len(a) + 1, int); re_[np.array(keep) + 1] = np.arange(1, len(keep) + 1)
            a.table = [a.table[i] for i in keep]; a.lh, a.rh = re_[a.lh], re_[a.rh]
        return a


def _hue(s):
    import colorsys, zlib
    k = zlib.crc32(str(s).encode())
    return [255 * c for c in colorsys.hsv_to_rgb((k % 997) / 997, .45 + (k >> 10) % 30 / 100, .75 + (k >> 16) % 20 / 100)]


@lru_cache(maxsize=1)
def _bundled():
    return {p.stem for p in (DATA / 'atlases').glob('*.npz')}


@lru_cache(maxsize=1)
def _bundled_sub():
    return {p.stem for p in (DATA / 'subcortex').glob('*.npz')}


def list_atlases():
    """Print-friendly list of (name, regions, description) for every available atlas."""
    out = []
    key = lambda s: [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]
    for kind, S in (('atlases', _bundled()), ('subcortex', _bundled_sub())):
        for n in sorted(S, key=key):
            with np.load(DATA / kind / f'{n}.npz') as z: m = json.loads(str(z['meta']))
            out.append((n, len(m['table']), m['desc'], m['cite']))
    if any(unc_path(a).exists() for a in UNC_AGES):
        for n, (f, d, c) in UNC_ATLASES.items():
            try: out.append((n, len(load_atlas(n)), d, c))
            except KeyError: pass    # field missing from this release
    return out


def canonical_atlas(name):
    s = re.sub(r'[^a-z0-9]', '', str(name).lower())
    if s in ALIASES and ALIASES[s]: return ALIASES[s]
    # the size is one of the ten published ones, so that '200_17n' cannot be read as '2001' + '7n'
    m = re.fullmatch(r'(?:schaefer(?:2018)?|yeo(?=\d00))(1000|[1-9]00)(?:parcels)?(?:(?:x|yeo)?(7|17)(?:n|networks?)?)?(?:order)?', s)
    if m: return f'schaefer{m.group(1)}' + ('_17n' if m.group(2) == '17' else '')
    for n in _bundled() | _bundled_sub() | set(UNC_ATLASES):
        if re.sub(r'[^a-z0-9]', '', n) == s: return n
    m = re.fullmatch(r'melbournes?(\d)', s) or re.fullmatch(r'tians?(\d)', s)
    if m: return f'tian_s{m.group(1)}'
    alln = sorted(_bundled() | _bundled_sub() | set(UNC_ATLASES))
    raise ValueError(f'unknown atlas {name!r}. ' + (f'Did you mean {", ".join(difflib.get_close_matches(str(name), alln, 3, .4))}? ' if difflib.get_close_matches(str(name), alln, 3, .4) else '')
                     + 'Run encelux.list_atlases().')


def load_atlas(name) -> Atlas:
    """Load an atlas by name (case and punctuation are ignored)."""
    if isinstance(name, Atlas): return name
    return _load_atlas(canonical_atlas(name))


@lru_cache(maxsize=32)
def _load_atlas(n):
    if n in _bundled():
        z = _npz(str(DATA / 'atlases' / f'{n}.npz')); m = json.loads(str(z['meta']))
        return Atlas(n, m['table'], z['lh'].astype(int), z['rh'].astype(int), m['desc'], m['cite'], m.get('native'), m.get('subcortex'), bundled=True)
    if n in _bundled_sub():
        with np.load(DATA / 'subcortex' / f'{n}.npz') as z: m = json.loads(str(z['meta']))
        return Atlas(n, m['table'], desc=m['desc'], cite=m['cite'], subcortex=n, bundled=True)
    f, desc, cite = UNC_ATLASES[n]
    have = [a for a in UNC_AGES if unc_path(a).exists()]
    if not have: _unc_arrays('01')
    d = _unc_arrays(have[0])
    if f'lh_{f}' not in d: raise KeyError(f'{f} is not in the imported UNC files')
    # 0 = unlabelled / medial wall. Some fields store FreeSurfer colour codes as ids: the regions are then
    # numbered 1..n by ascending code (kept as 'native_id'), and the code gives the colour.
    a = Atlas.from_arrays(d[f'lh_{f}'], d[f'rh_{f}'], name=n, mesh='unc'); a.desc, a.cite = desc, cite; code = max(r['id'] for r in a.table) > 5000
    k = {h: 0 for h in 'LR'}
    for r in a.table:
        k[r['hemi']] += 1; r['native_id'] = r.pop('id'); r['label'] = f"region{k[r['hemi']]}"; r['name'] = f"{r['hemi']}_{r['label']}"
        r['rgb'] = [r['native_id'] >> q & 255 for q in (0, 8, 16)] if code else [int(x) for x in _hue(str(k[r['hemi']]))]
    return a


@lru_cache(maxsize=16)
def _unc_native(name, age):
    """UNC's own DK / HCP-MMP / Destrieux labels, matched through FreeSurfer annotation colours."""
    a = _load_atlas(name); d = _unc_arrays(age); out = {}
    for h, H in (('lh', 'L'), ('rh', 'R')):
        key = f'{h}_{a.native}'
        if key not in d: return {'L': a.lh, 'R': a.rh}
        code = {r['rgb'][0] + 256 * r['rgb'][1] + 65536 * r['rgb'][2]: i + 1 for i, r in enumerate(a.table) if r['hemi'] == H and r.get('structure', 'cortex') == 'cortex'}
        x = d[key]; u, inv = np.unique(x, return_inverse=True)
        o = np.array([code.get(int(c), 0) for c in u])
        if len(set(o[o > 0])) != len(code):
            raise ValueError(f'UNC {a.native} colours do not match the {name} colour table ({len(set(o[o > 0]))}/{len(code)} regions)')
        out[H] = o[inv]
    return out


@lru_cache(maxsize=16)
def _to_fslr(name):
    z = _npz(str(DATA / 'atlases' / f'{name}.npz'))
    if 'lh_32k' in z:                       # the authors' own fs_LR labels
        return {'L': z['lh_32k'].astype(int), 'R': z['rh_32k'].astype(int)}
    return _resample_fslr(_load_atlas(name))


def _resample_fslr(a):
    from .mapping import surface_to_surface
    return surface_to_surface({'L': a.lh, 'R': a.rh}, 'fsaverage', 'fslr32k', kind='label')
