"""One-time import of the UNC 4D Infant Cortical Surface Atlas (V1.11, VTK format).

The atlas is free for academic research but owned by UNC-Chapel Hill, so it is
converted on your computer into a private cache instead of being bundled.
"""
from pathlib import Path

import numpy as np

SURF = {'InnerSurf': 'white', 'MiddleSurf': 'mid', 'OuterSurf': 'pial', 'InflateSurf': 'inflated'}
PAR = ('par_FS', 'par_MMP', 'par_fs2009', 'par_Wang06', 'par_Wang17', 'par_Wang2021AgeCommon', 'par_Wang2021AgeDependent',
       'par_Ying2022', 'par_Ying2023_gene_area', 'par_Ying2023_gene_thickness')
# native UNC parcellations exposed as atlases: short name -> (field, description, citation)
# par_Wang300 is left out: in the V1.11 VTK files it holds ~18,500 distinct values, not 300 parcels
UNC_ATLASES = {
    'unc_wang6': ('par_Wang06', 'UNC infant cortical-thickness developmental parcellation, 6 per hemisphere', 'Wang et al. 2019 PNAS 116:15855'),
    'unc_wang17': ('par_Wang17', 'UNC infant cortical-thickness developmental parcellation, 17 per hemisphere', 'Wang et al. 2019 PNAS 116:15855'),
    'unc_wang2021': ('par_Wang2021AgeCommon', 'UNC infant fine-grained functional parcellation (age-common, 430 labelled parcels per hemisphere)', 'UNC infant surface atlas V1.10 manual'),
    'unc_ying18': ('par_Ying2022', 'UNC infant surface-area developmental parcellation, 18 labels per hemisphere', 'doi:10.1073/pnas.2121748119'),
    'unc_gene_area': ('par_Ying2023_gene_area', 'UNC infant genetically informed parcellation (area)', 'J Neurosci 43:6010 (2023)'),
    'unc_gene_thickness': ('par_Ying2023_gene_thickness', 'UNC infant genetically informed parcellation (thickness)', 'J Neurosci 43:6010 (2023)'),
}


def read_vtk(path, want=()):
    """Read an ASCII legacy VTK polydata file: vertices, triangles and chosen scalars."""
    L = open(path, 'rb').read().split(b'\n')
    i = next(k for k, s in enumerate(L[:20]) if s.startswith(b'POINTS'))
    n = int(L[i].split()[1]); buf = []; i += 1
    while sum(map(len, buf[-1:])) >= 0 and not L[i].startswith((b'POLYGONS', b'TRIANGLE')):
        buf.append(L[i]); i += 1
    out = {'v': np.array(b' '.join(buf).split(), float).reshape(n, 3)}
    m = int(L[i].split()[1])
    t = np.array(b' '.join(L[i + 1:i + 1 + m]).split(), np.int64).reshape(m, 4)
    if not (t[:, 0] == 3).all(): raise ValueError(f'{path}: only triangle meshes are supported')
    out['f'] = t[:, 1:]; i += 1 + m
    while i < len(L):
        s = L[i].split()
        if len(s) > 1 and s[0] == b'SCALARS':
            k = s[1].decode()
            if k in want: out[k] = np.array(b' '.join(L[i + 2:i + 2 + n]).split(), float)
            i += 2 + n
        else: i += 1
    return out


def import_unc(folder, ages=None, verbose=True):
    """Convert the VTK atlas to encelux's cache and verify it against fsaverage."""
    from .surfaces import UNC_AGES, cached_ao, fsaverage_arrays, unc_path
    folder = Path(folder).expanduser()
    if not any((folder / a).is_dir() for a in UNC_AGES):
        c = [p for p in folder.glob('**/UNC-Infant*') if any((p / a).is_dir() for a in UNC_AGES)]
        if not c: raise FileNotFoundError(f'no month folders (01, 03, ...) found under {folder}')
        folder = c[0]
    ages = [str(a).zfill(2) for a in ages] if ages else [a for a in UNC_AGES if (folder / a).is_dir()]
    fs = fsaverage_arrays(); done = []
    for a in ages:
        d = {}
        for h in ('lh', 'rh'):
            for fn, k in SURF.items():
                r = read_vtk(folder / a / f'SparseAtlas_{a}_{h}.{fn}.vtk', PAR + ('Convexity',) if k == 'white' else ())
                v, f = r['v'], r['f']
                # vertex i of the UNC mesh must be vertex i of fsaverage
                ref = np.sort(fs[f'{h}_faces'], 1); mine = np.sort(f, 1)
                if len(v) != len(fs[f'{h}_pial']) or not np.array_equal(ref[np.lexsort(ref.T)], mine[np.lexsort(mine.T)]):
                    raise ValueError(f'{a}/{h}.{fn}: mesh topology differs from fsaverage, atlases cannot be mapped')
                # and it must be oriented right-anterior-superior, not mirrored
                p = fs[f'{h}_pial'] - fs[f'{h}_pial'].mean(0); q = v - v.mean(0)
                U, _, Vt = np.linalg.svd(p.T @ q); Q = U @ Vt
                if np.linalg.det(U @ Vt) < 0 or np.trace(Q) < 2.8:
                    raise ValueError(f'{a}/{h}.{fn}: unexpected orientation')
                d[f'{h}_{k}'] = v.astype(np.float32)
                if k == 'white':
                    d[f'{h}_sulc'] = r['Convexity'].astype(np.float32)
                    for s in PAR:
                        if s in r: d[f'{h}_{s}'] = np.rint(r[s]).astype(np.int64)
                    r0 = np.corrcoef(fs[f'{h}_sulc'], r['Convexity'])[0, 1]
                    if r0 < .7: raise ValueError(f'{a}/{h}: folding does not match fsaverage (r = {r0:.2f})')
                    if verbose: print(f'  {a} months {h}: same vertices as fsaverage, sulcal depth r = {r0:.3f}', flush=True)
            d[f'{h}_faces'] = fs[f'{h}_faces']; d[f'{h}_cortex'] = fs[f'{h}_cortex']
        mid = (d['lh_pial'][:, 0].max() + d['rh_pial'][:, 0].min()) / 2     # put the midline at x = 0
        yz = np.concatenate([d['lh_pial'], d['rh_pial']])[:, 1:].mean(0)
        d['origin'] = np.array([mid, *yz])
        for h in ('lh', 'rh'):
            for k in SURF.values(): d[f'{h}_{k}'] = (d[f'{h}_{k}'] - d['origin']).astype(np.float32)
            for k in ('pial', 'white', 'inflated'):
                d[f'{h}_ao_{k}'] = np.rint(255 * cached_ao(d[f'{h}_{k}'], d[f'{h}_faces'], 64, 600)).astype(np.uint8)
        p = unc_path(a); p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **d); done.append(p)
        if verbose: print(f'  saved {p}', flush=True)
    return done
