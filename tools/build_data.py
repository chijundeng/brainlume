"""Rebuild encelux's bundled data from the original published files.

This is the provenance record: every array shipped in ``encelux/data`` is
produced here from an upstream file, with no manual editing.

    python tools/build_data.py --fs $SUBJECTS_DIR/fsaverage --repos DIR --bn DIR
"""
import argparse, glob, json, re, sys
from pathlib import Path
import nibabel as nib
import numpy as np
import scipy.io as sio
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from encelux.raster import ambient_occlusion
from encelux.meshing import label_volume_to_mesh
from nibabel.freesurfer import read_annot, read_geometry, read_morph_data

ap = argparse.ArgumentParser()
ap.add_argument('--fs', required=True); ap.add_argument('--repos', required=True); ap.add_argument('--bn', required=True)
ap.add_argument('--only', default='')
a = ap.parse_args()
FS, R, BN = Path(a.fs), Path(a.repos), Path(a.bn)
OUT = Path(__file__).resolve().parents[1] / 'encelux' / 'data'
CBIG = R / 'CBIG'
HEMI = ('lh', 'rh'); N = 163842


def outward(v, f):
    """Orient faces so normals point out of the brain."""
    f = f.astype(np.int32)
    vol = np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum()
    return f if vol > 0 else f[:, ::-1]


def read_flat_patch(fn):
    """FreeSurfer binary patch -> (N,3) with NaN outside the patch."""
    b = open(fn, 'rb').read()
    n = int(np.frombuffer(b, '>i4', 1, 4)[0])
    rec = np.frombuffer(b, np.dtype([('i', '>i4'), ('x', '>f4', 3)]), n, 8)
    out = np.full((N, 3), np.nan, np.float32)
    out[np.abs(rec['i']) - 1] = rec['x']
    return out


def surfaces():
    d = {}
    for h in HEMI:
        for k, fn in dict(white='white', pial='pial', inflated='inflated', semi='pial_semi_inflated', sphere='sphere.reg').items():
            v, f = read_geometry(FS / 'surf' / f'{h}.{fn}')[:2]
            assert len(v) == N
            d[f'{h}_{k}'] = v.astype(np.float32)
            if k == 'pial': d[f'{h}_faces'] = outward(v, f)
        d[f'{h}_flat'] = read_flat_patch(FS / 'surf' / f'{h}.cortex.patch.flat')
        for k in ('sulc', 'curv', 'thickness'):
            d[f'{h}_{k}'] = read_morph_data(FS / 'surf' / f'{h}.{k}').astype(np.float32)
        lab = nib.freesurfer.read_label(FS / 'label' / f'{h}.cortex.label')
        m = np.zeros(N, bool); m[lab] = True
        d[f'{h}_cortex'] = m
        ras = sio.loadmat(CBIG / f'stable_projects/registration/Wu2017_RegistrationFusion/bin/final_warps_FS5.3/{h}.avgMapping_allSub_RF_ANTs_MNI152_orig_to_fsaverage.mat')['ras']
        d[f'{h}_mni152'] = ras.T.astype(np.float32)
        H = 'L' if h == 'lh' else 'R'
        for k in ('white', 'pial', 'semi', 'inflated'):
            d[f'{h}_ao_{k}'] = np.rint(255 * ambient_occlusion(d[f'{h}_{k}'], d[f'{h}_faces'])).astype(np.uint8)
        for o in ('5', '6'):
            g = nib.load(glob.glob(str(CBIG / f'data/templates/surface/standard_mesh_atlases_20170508/resample_fsaverage/fsaverage{o}_std_sphere.{H}.*.surf.gii'))[0])
            x, f = g.agg_data()
            assert np.abs(x - d[f'{h}_sphere'][:len(x)]).max() < 1e-3, 'mesh is not nested'
            d[f'{h}_faces{o}'] = outward(x, f)
    for h in HEMI: np.savez_compressed(OUT / f'surfaces/fsaverage_{h}.npz', **{k: v for k, v in d.items() if k.startswith(h)})

    d = {}
    T = CBIG / 'data/templates/surface/fs_LR_32k'
    for h, H in zip(HEMI, 'LR'):
        for k, fn in dict(white='white_orig', pial='pial_orig', inflated='inflated', semi=None, very_inflated='very_inflated').items():
            if fn is None: continue
            v, f = nib.load(T / f'fsaverage.{H}.{fn}.32k_fs_LR.surf.gii').agg_data()
            d[f'{h}_{k}'] = v.astype(np.float32)
            if k == 'pial': d[f'{h}_faces'] = outward(v, f)
        # fs_LR vertices expressed on the fsaverage sphere. The 2016 release is used on purpose: carrying
        # fsaverage pial coordinates through it reproduces the published fs_LR pial surface to 0.2 mm,
        # whereas the file in CBIG's 20170508 folder is off by 1.6 mm (see tests/test_mapping.py).
        g = nib.load(CBIG / f'data/templates/surface/standard_mesh_atlases_20160827/resample_fsaverage/fs_LR-deformed_to-fsaverage.{H}.sphere.32k_fs_LR.surf.gii')
        d[f'{h}_sphere'] = g.agg_data()[0].astype(np.float32)
        for k in ('white', 'pial', 'inflated', 'very_inflated'):
            d[f'{h}_ao_{k}'] = np.rint(255 * ambient_occlusion(d[f'{h}_{k}'], d[f'{h}_faces'])).astype(np.uint8)
    np.savez_compressed(OUT / 'surfaces/fslr32k.npz', **d)


def save_atlas(name, lab, table, **meta):
    n = len(table)
    for h in HEMI:
        assert lab[h].shape == (N,) and lab[h].max() <= n
    used = np.unique(np.concatenate([lab[h] for h in HEMI])); used = used[used > 0]
    cort = [i + 1 for i, r in enumerate(table) if r.get('structure', 'cortex') == 'cortex']
    assert set(cort) == set(used.tolist()), (name, set(cort) ^ set(used.tolist()))
    for i, r in enumerate(table):
        if r.get('structure', 'cortex') == 'cortex':
            h = 'lh' if r['hemi'] == 'L' else 'rh'; o = 'rh' if h == 'lh' else 'lh'
            assert (lab[h] == i + 1).any() and not (lab[o] == i + 1).any(), (name, r)
    np.savez_compressed(OUT / 'atlases' / f'{name}.npz', lh=lab['lh'].astype(np.int16), rh=lab['rh'].astype(np.int16),
                        meta=json.dumps(dict(name=name, table=table, **meta)))
    print(f'{name:24s} {n:5d} regions')


SKIP = re.compile(r'^(unknown.*|corpuscallosum|\?\?\?|medial.?wall|freesurfer_defined_medial_wall|background.*|.*medial_wall.*)$', re.I)


def from_annot(name, patt, clean=lambda s: s, network=None, fix={}, **meta):
    """LH regions in colour-table order, then RH regions in colour-table order."""
    lab, table = {}, []
    for h in HEMI:
        l, c, nm = read_annot(str(patt).format(h=h)); nm = [fix.get((h, x.decode().strip()), x.decode().strip()) for x in nm]
        out = np.zeros(N, int)
        for i, s in enumerate(nm):
            if SKIP.match(s) or not (l == i).any(): continue
            H = 'L' if h == 'lh' else 'R'
            row = dict(label=clean(s), hemi=H, name=f'{H}_{clean(s)}', rgb=[int(x) for x in c[i, :3]])
            if network: row['network'] = network(s)
            table.append(row); out[l == i] = len(table)
        lab[h] = out
    save_atlas(name, lab, table, **meta)


def atlases():
    L = FS / 'label'
    dk = 'Desikan et al. 2006 NeuroImage 31:968-980'
    from_annot('dk', L / '{h}.aparc.annot', cite=dk, desc='Desikan-Killiany, 68 regions, FreeSurfer aparc order', native='par_FS')
    from_annot('destrieux', L / '{h}.aparc.a2009s.annot', cite='Destrieux et al. 2010 NeuroImage 53:1-15', desc='Destrieux aparc.a2009s, 148 regions', native='par_fs2009')
    # rh.PALS_B12_Brodmann.annot calls the medial wall 'Brodmann.33' and area 33 'GUSTATORY': both have the colour and the
    # mirrored position of the left 'MEDIAL.WALL' and 'Brodmann.33'
    from_annot('brodmann', L / '{h}.PALS_B12_Brodmann.annot', fix={('rh', 'Brodmann.33'): 'MEDIAL.WALL', ('rh', 'GUSTATORY'): 'Brodmann.33'}, clean=lambda s: s.replace('Brodmann.', 'BA'), cite='Van Essen 2005 NeuroImage 28:635-662', desc='Brodmann areas (PALS-B12), 82 regions; two right-hemisphere names of the FreeSurfer file corrected')
    yeo = 'Yeo et al. 2011 J Neurophysiol 106:1125-1165'
    n7 = ['Visual', 'Somatomotor', 'Dorsal attention', 'Ventral attention', 'Limbic', 'Frontoparietal', 'Default']
    from_annot('yeo7', L / '{h}.Yeo2011_7Networks_N1000.annot', clean=lambda s: n7[int(s.split('_')[-1]) - 1], cite=yeo, desc='Yeo 7 networks per hemisphere (14 values)')
    from_annot('yeo17', L / '{h}.Yeo2011_17Networks_N1000.annot', clean=lambda s: 'Network' + s.split('_')[-1], cite=yeo, desc='Yeo 17 networks per hemisphere (34 values)')
    P = CBIG / 'stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/FreeSurfer5.3/fsaverage/label'
    for net in (7, 17):
        for k in range(100, 1001, 100):
            from_annot(f'schaefer{k}' + ('' if net == 7 else '_17n'), P / f'{{h}}.Schaefer2018_{k}Parcels_{net}Networks_order.annot',
                       clean=lambda s: re.sub(r'^\d+Networks_[LR]H_', '', s), network=lambda s: s.split('_')[2],
                       cite='Schaefer et al. 2018 Cereb Cortex 28:3095-3114', desc=f'Schaefer 2018, {k} parcels, {net}-network order')
    for s, k in zip(range(2, 6), (114, 216, 446, 1002)):
        from_annot(f'lausanne{k}', R / f'tst_connectomemapper3/cmtklib/data/parcellation/lausanne2018/{{h}}.lausanne2018.scale{s}.annot',
                   cite='Cammoun et al. 2012 J Neurosci Methods 203:386-397', desc=f'Lausanne 2018 scale {s}: Desikan-Killiany subdivided, {k} regions')
    sub = [str(p) for p in R.glob('tst_subParcellation/500mm*')][0]
    from_annot('dk308', sub + '/{h}.500.aparc.annot', cite='Romero-Garcia et al. 2012 NeuroImage 59:3522-3532', desc='DK-308: Desikan-Killiany subdivided into ~500 mm2 parcels')
    from_annot('hcpmmp', R / 'tst_ggsegGlasser/data-raw/{h}.HCPMMP1.annot', clean=lambda s: re.sub(r'^[LR]_|_ROI$', '', s),
               cite='Glasser et al. 2016 Nature 536:171-178', desc='HCP-MMP1.0, 360 areas, LH 1-180 then RH 181-360', native='par_MMP')
    # Brainnetome: published region ids 1-246 (odd = left, even = right, 211-246 subcortical)
    rows = [l.split() for l in open(BN / 'BN_Atlas_246_LUT.txt') if l.strip()]
    rows = [r for r in rows if int(r[0]) > 0]; assert [int(r[0]) for r in rows] == list(range(1, 247))
    table = [dict(label=r[1][:-2], hemi=r[1][-1], name=f'{r[1][-1]}_{r[1][:-2]}', rgb=[int(x) for x in r[2:5]],
                  structure='cortex' if int(r[0]) <= 210 else 'subcortex', **({} if int(r[0]) <= 210 else {'sub_index': int(r[0]) - 210})) for r in rows]
    ids = {r[1]: int(r[0]) for r in rows}; lab = {}
    for h in HEMI:
        l, c, nm = read_annot(BN / f'fsaverage/label/{h}.BN_Atlas.annot'); out = np.zeros(N, int)
        for i, s in enumerate(nm):
            s = s.decode()
            if s in ids: out[l == i] = ids[s]
        lab[h] = out
    save_atlas('brainnetome', lab, table, cite='Fan et al. 2016 Cereb Cortex 26:3508-3526', subcortex='brainnetome_sub',
               desc='Brainnetome, 246 regions in published id order (odd = L, even = R; 211-246 subcortical)')


# MNI152 -> fsaverage (MNI305) scanner RAS; inverse of the matrix published by FreeSurfer
# (surfer.nmr.mgh.harvard.edu/fswiki/CoordinateSystems, section 8b)
M305_152 = np.array([[.9975, -.0073, .0176, -.0429], [.0146, 1.0009, -.0024, 1.5496], [-.0130, -.0093, .9971, 1.1840], [0, 0, 0, 1]])
M152_305 = np.linalg.inv(M305_152)
ASEG = [('accumbens', 26, 58), ('amygdala', 18, 54), ('caudate', 11, 50), ('hippocampus', 17, 53), ('pallidum', 13, 52), ('putamen', 12, 51), ('thalamus', 10, 49)]
EXTRA = [('ventralDC', 28, 60), ('lateralventricle', 4, 43), ('cerebellum', 8, 47)]


def lut():
    out = {}
    for l in open(FS.parents[1] / 'FreeSurferColorLUT.txt'):
        p = l.split()
        if len(p) >= 5 and p[0].isdigit(): out[int(p[0])] = [int(x) for x in p[2:5]]
    return out


def save_sub(name, vol, aff, items, desc, cite, sigma=1.):
    """items: (label, hemi, id, rgb or None)."""
    V, F, L, A, table, off = [], [], [], [], [], 0
    PAL = ['#4E79A7', '#E39C5A', '#7FB285', '#C8635F', '#8C7AAE', '#6BB1B8', '#D9B44A', '#B07AA1', '#5B8E55', '#9C755F', '#89A9D6', '#E3A6A1',
           '#3F6F7A', '#BFC96A', '#A65C85', '#7A8794', '#F0C48A', '#5D6DB0', '#98C9A3', '#A34A3E']
    order = list(dict.fromkeys(it[0] for it in items))
    for i, (lab, hemi, key, rgb) in enumerate(items):
        v, f = label_volume_to_mesh(np.isin(vol, key), aff, sigma=sigma)
        side = np.median(v[:, 0])
        assert hemi == 'B' or (side < 0) == (hemi == 'L'), (name, lab, hemi, side)
        if rgb is None: h_ = PAL[order.index(lab) % len(PAL)]; rgb = [int(h_[k:k + 2], 16) for k in (1, 3, 5)]
        table.append(dict(label=lab, hemi=hemi, name=f'{hemi}_{lab}' if hemi != 'B' else lab, rgb=rgb, structure='subcortex',
                          volume_mm3=float(np.isin(vol, key).sum() * abs(np.linalg.det(aff[:3, :3])))))
        V.append(v); F.append(f + off); L.append(np.full(len(v), i + 1)); off += len(v)
        A.append(np.rint(255 * ambient_occlusion(v, f, n_dirs=48, size=300)).astype(np.uint8))
    np.savez_compressed(OUT / 'subcortex' / f'{name}.npz', v=np.concatenate(V).astype(np.float32), f=np.concatenate(F).astype(np.int32),
                        lab=np.concatenate(L).astype(np.int16), ao=np.concatenate(A), meta=json.dumps(dict(name=name, table=table, desc=desc, cite=cite)))
    print(f'{name:20s} {len(items):3d} structures, {off} vertices')


def subcortex():
    im = nib.load(FS / 'mri/aseg.mgz'); vol = np.asarray(im.dataobj); aff = im.affine; C = lut()
    fis = 'Fischl et al. 2002 Neuron 33:341-355'
    it = [(n, h, [l if h == 'L' else r], C[l]) for h in 'LR' for n, l, r in ASEG]
    save_sub('aseg', vol, aff, it, 'FreeSurfer aseg, 14 regions, ENIGMA order (alphabetical, L then R)', fis)
    it = it + [(n, h, [l if h == 'L' else r], C[l]) for h in 'LR' for n, l, r in EXTRA] + [('brainstem', 'B', [16], C[16])]
    save_sub('aseg_full', vol, aff, it, 'aseg plus ventral DC, lateral ventricles, cerebellum and brainstem (21)', fis)
    S = R / 'subcortex_visualization/subcortex_visualization/atlases/MNI152NLin6Asym'
    tian = 'Tian et al. 2020 Nat Neurosci 23:1421-1432'
    for src, name, desc, cite in [
        ('Melbourne_S1', 'tian_s1', 'Melbourne Subcortex Atlas scale I', tian), ('Melbourne_S2', 'tian_s2', 'Melbourne Subcortex Atlas scale II', tian),
        ('Melbourne_S3', 'tian_s3', 'Melbourne Subcortex Atlas scale III', tian), ('Melbourne_S4', 'tian_s4', 'Melbourne Subcortex Atlas scale IV', tian),
        ('Brainnetome_subcortex', 'brainnetome_sub', 'Brainnetome subcortical regions (ids 211-246)', 'Fan et al. 2016 Cereb Cortex 26:3508-3526'),
        ('CIT168_subcortex', 'cit168', 'CIT168 subcortical nuclei', 'Pauli et al. 2018 Sci Data 5:180063'),
        ('Thalamus_HCP', 'thalamus_hcp', 'Thalamic nuclei from HCP diffusion data', 'Najdenovska et al. 2018 Sci Data 5:180270'),
        ('Thalamus_THOMAS', 'thalamus_thomas', 'THOMAS thalamic nuclei', 'Saranathan et al. 2021 Sci Data 8:275; Su et al. 2019 NeuroImage 194:272-282'),
        ('SUIT_cerebellar_lobule', 'suit', 'SUIT cerebellar lobules', 'Diedrichsen et al. 2009 NeuroImage 46:39-46')]:
        im = nib.load(S / src / f'{src}.nii.gz'); raw = np.asarray(im.dataobj); vol = np.rint(raw).astype(int)
        assert np.abs(raw - vol).max() < .5
        rows = [l.strip().lstrip('\ufeff').split(',') for l in open(S / src / f'{src}_lookup.csv', encoding='utf-8')]
        rows = sorted([(int(r[0]), r[1].strip()) for r in rows if r[0].isdigit()])
        assert {r[0] for r in rows} == set(np.unique(vol)) - {0}, (name, {r[0] for r in rows} ^ (set(np.unique(vol)) - {0}))
        items = []
        for k, s in rows:
            m = re.match(r'^(.*?)[-_](lh|rh|LH|RH|L|R)$', s)
            items.append((m.group(1), m.group(2)[0].upper(), [k], None) if m else (s, 'B', [k], None))
        save_sub(name, vol, M152_305 @ im.affine, items, desc, cite, sigma=1.35 if src.startswith('Melb') else .9)


def dk83():
    """DK cortex + aseg in the widely used 83-region order (L cortex, L subcortex, R cortex, R subcortex, brainstem)."""
    z = np.load(OUT / 'atlases/dk.npz'); t = json.loads(str(z['meta']))['table']
    s = json.loads(str(np.load(OUT / 'subcortex/aseg_full.npz')['meta']))['table']; si = {r['name']: i + 1 for i, r in enumerate(s)}
    order = ['thalamus', 'caudate', 'putamen', 'pallidum', 'accumbens', 'hippocampus', 'amygdala']; table = []
    remap = np.zeros(69, int)
    for H, k0 in (('L', 0), ('R', 34)):
        for k in range(34): table.append(dict(t[k0 + k], structure='cortex')); remap[k0 + k + 1] = len(table)
        for n in order: table.append(dict(s[si[f'{H}_{n}'] - 1], structure='subcortex', sub_index=si[f'{H}_{n}']))
    table.append(dict(s[si['brainstem'] - 1], structure='subcortex', sub_index=si['brainstem']))
    save_atlas('dk83', {h: remap[z[h]] for h in HEMI}, table, cite='Desikan et al. 2006; Fischl et al. 2002', subcortex='aseg_full',
               desc='Desikan-Killiany + aseg, 83 regions (L cortex 1-34, L subcortex 35-41, R cortex 42-75, R subcortex 76-82, brainstem 83)')


if a.only in ('', 'surfaces'): surfaces()
if a.only in ('', 'atlases'): atlases()
if a.only in ('', 'subcortex'): subcortex()
if a.only in ('', 'subcortex', 'dk83'): dk83()


def native_fslr():
    """Attach the authors' own fs_LR 32k labels, so nothing is resampled on that mesh."""
    C = CBIG / 'stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/HCP/fslr32k/cifti'

    def attach(name, x):
        p = OUT / 'atlases' / f'{name}.npz'; z = dict(np.load(p)); n = len(json.loads(str(z['meta']))['table'])
        L, R_ = x[:32492], x[32492:]
        t = json.loads(str(z['meta']))['table']
        for lab, H in ((L, 'L'), (R_, 'R')):
            assert all(t[i - 1]['hemi'] == H for i in np.unique(lab[lab > 0])), name
        z['lh_32k'], z['rh_32k'] = L.astype(np.int16), R_.astype(np.int16); np.savez_compressed(p, **z)
        print(name, 'native fs_LR labels:', len(np.unique(x[x > 0])), 'of', n)

    for net in (7, 17):
        for k in range(100, 1001, 100):
            b = open(C / f'Schaefer2018_{k}Parcels_{net}Networks_order.dlabel.nii', 'rb').read()
            off = int(np.frombuffer(b, '<i8', 1, 168)[0]); dt = int(np.frombuffer(b, '<i2', 1, 12)[0])
            x = np.frombuffer(b, {16: '<f4', 8: '<i4', 4: '<i2'}[dt], 64984, off)
            attach(f'schaefer{k}' + ('' if net == 7 else '_17n'), np.rint(x).astype(int))
    import zipfile, io
    zf = zipfile.ZipFile(glob.glob(str(R.parent / 'work/dl/hcp_utils*.whl'))[0])
    m = np.load(io.BytesIO(zf.read('hcp_utils/data/mmp_1.0.npz')), allow_pickle=True); g = np.load(io.BytesIO(zf.read('hcp_utils/data/fMRI_vertex_info_32k.npz')))
    t = json.loads(str(np.load(OUT / 'atlases/hcpmmp.npz')['meta']))['table']; pos = {r['name']: i + 1 for i, r in enumerate(t)}
    names = [str(s) for s in m['labels']]; ids = m['ids']; conv = {int(i): pos[s] for i, s in zip(ids, names) if s in pos}; assert len(conv) == 360
    x = np.zeros(64984, int); cort = m['map_all'][:len(g['grayl']) + len(g['grayr'])]
    x[np.r_[g['grayl'], g['grayr'] + 32492]] = [conv.get(int(i), 0) for i in cort]
    attach('hcpmmp', x)


if a.only in ('', 'atlases', 'fslr'): native_fslr()
