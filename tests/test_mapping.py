"""Accuracy tests. The first rule of this package: every value sits on the right vertex."""
import numpy as np
import pytest

import encelux as ex
from encelux.atlases import split_hemi
from encelux.mapping import _weights, M305_152
from encelux.raster import rasterize, view_matrix
from encelux.surfaces import fsaverage_arrays, fslr_arrays, load_surface, unc_path

ALL = [a for a in ex.list_atlases()]
CORT = [n for n, *_ in ALL if ex.load_atlas(n).lh is not None]
DK = ['bankssts', 'caudalanteriorcingulate', 'caudalmiddlefrontal', 'cuneus', 'entorhinal', 'fusiform', 'inferiorparietal', 'inferiortemporal', 'isthmuscingulate', 'lateraloccipital', 'lateralorbitofrontal', 'lingual',
      'medialorbitofrontal', 'middletemporal', 'parahippocampal', 'paracentral', 'parsopercularis', 'parsorbitalis', 'parstriangularis', 'pericalcarine', 'postcentral', 'posteriorcingulate', 'precentral', 'precuneus',
      'rostralanteriorcingulate', 'rostralmiddlefrontal', 'superiorfrontal', 'superiorparietal', 'superiortemporal', 'supramarginal', 'frontalpole', 'temporalpole', 'transversetemporal', 'insula']


def test_dk_order_is_the_freesurfer_order():
    assert ex.load_atlas('dk').names == ['L_' + s for s in DK] + ['R_' + s for s in DK]


@pytest.mark.parametrize('name,n', [('dk', 68), ('dk83', 83), ('dk308', 308), ('destrieux', 148), ('hcpmmp', 360), ('brainnetome', 246), ('schaefer100', 100), ('schaefer200', 200), ('schaefer400', 400), ('schaefer1000', 1000), ('yeo7', 14), ('yeo17', 34)])
def test_sizes(name, n): assert len(ex.load_atlas(name)) == n


@pytest.mark.parametrize('name', [n for n in CORT if not n.startswith('unc')])
def test_every_region_exists_in_its_own_hemisphere(name):
    a = ex.load_atlas(name); c = np.flatnonzero(a.is_cortex) + 1; H = a.hemis
    assert set(np.unique(a.lh)) - {0} == {i for i in c if H[i - 1] == 'L'}
    assert set(np.unique(a.rh)) - {0} == {i for i in c if H[i - 1] == 'R'}


def test_known_anatomy():
    """Landmarks in RAS millimetres catch swapped hemispheres, axes or shuffled labels."""
    a = ex.load_atlas('dk'); S = load_surface('fsaverage', 'pial', ao=False); lab = a.vertex_labels(S)
    c = {r['name']: S[r['hemi']].v[lab[r['hemi']] == i + 1].mean(0) for i, r in enumerate(a.table)}
    for h, sg in (('L', -1), ('R', 1)):
        assert all(sg * c[f'{h}_{s}'][0] > 0 for s in DK)
        assert c[f'{h}_frontalpole'][1] > 50 and c[f'{h}_pericalcarine'][1] < -70 and c[f'{h}_paracentral'][2] > 45 and c[f'{h}_temporalpole'][2] < -20
        assert c[f'{h}_precentral'][1] > c[f'{h}_postcentral'][1]
        assert abs(c[f'{h}_supramarginal'][0]) > abs(c[f'{h}_precuneus'][0]) + 25


def test_fslr_registration_reproduces_published_surface():
    D, F = fsaverage_arrays(), fslr_arrays()
    for h in ('lh', 'rh'):
        i, w = _weights('fsaverage', 'fslr32k', h); q = (D[f'{h}_pial'][i] * w[..., None]).sum(1)
        assert np.linalg.norm(q - F[f'{h}_pial'], axis=1).mean() < .1


@pytest.mark.parametrize('m,n', [('fsaverage5', 10242), ('fsaverage6', 40962)])
def test_nested_meshes_share_vertices(m, n):
    a, b = load_surface('fsaverage', 'pial', ao=False), load_surface(m, 'pial', ao=False)
    assert np.array_equal(a.L.v[:n], b.L.v) and b.L.f.max() == n - 1


def test_resampling_round_trip():
    v = load_surface('fsaverage', 'pial', ao=False); x = {h: v[h].v[:, 1] for h in 'LR'}
    y = ex.surface_to_surface(ex.surface_to_surface(x, 'fsaverage', 'fslr32k'), 'fslr32k', 'fsaverage')
    assert np.corrcoef(x['L'], y['L'])[0, 1] > .999


def test_mni_volume_lands_on_the_right_place():
    """A volume holding its own coordinates must return each vertex's MNI152 position."""
    import nibabel as nib
    aff = np.array([[-2., 0, 0, 90], [0, 2, 0, -126], [0, 0, 2, -72], [0, 0, 0, 1]]); ijk = np.indices((91, 109, 91)).reshape(3, -1); xyz = (aff[:3, :3] @ ijk).T + aff[:3, 3]
    D = fsaverage_arrays(); m = D['lh_cortex']
    for k in range(3):
        s = ex.volume_to_surface(nib.Nifti1Image(xyz[:, k].reshape(91, 109, 91), aff))
        assert np.nanmax(np.abs(s['L'][m] - D['lh_mni152'][m, k])) < .01
    mid = (D['lh_white'] + D['lh_pial']) / 2; t = mid @ M305_152[:3, :3].T + M305_152[:3, 3]
    assert np.linalg.norm(t - D['lh_mni152'], axis=1)[m].mean() < 3


# ---- values ---------------------------------------------------------------
def test_names_and_vectors_agree():
    a = ex.load_atlas('dk'); x = np.arange(68.)
    d = {f'ctx-{"lh" if r["hemi"] == "L" else "rh"}-{r["label"]}': v for r, v in zip(a.table, x)}; k = list(d); np.random.default_rng(0).shuffle(k)
    assert np.array_equal(a.align({q: d[q] for q in k}), x)
    assert np.array_equal(a.align(x[34:], hemi='R')[34:], x[34:]) and np.isnan(a.align(x[34:], hemi='R')[:34]).all()
    assert np.array_equal(a.align(np.r_[x[34:], x[:34]], hemi_order='RL'), x)


def test_wrong_input_is_refused():
    a = ex.load_atlas('dk')
    for n in (34, 67, 70, 83):
        with pytest.raises(ValueError): a.align(np.zeros(n))
    with pytest.raises(KeyError): a.align({'L_precentrall': 1.})
    with pytest.raises(ValueError): a.align({'L_precentral': 1., 'lh_precentral': 2.})


@pytest.mark.parametrize('s,e', [('lh_insula', ('L', 'insula')), ('Right-Caudate', ('R', 'Caudate')), ('A8m_L', ('L', 'A8m')), ('ctx-rh-cuneus', ('R', 'cuneus')), ('lateralorbitofrontal', (None, 'lateralorbitofrontal')), ('rostralmiddlefrontal', (None, 'rostralmiddlefrontal'))])
def test_split_hemi(s, e): assert split_hemi(s) == e


# ---- picture ---------------------------------------------------------------
@pytest.mark.parametrize('atlas', ['dk', 'schaefer400', 'hcpmmp', 'brainnetome'])
@pytest.mark.parametrize('view', ['lateral', 'medial', 'dorsal', (35, 20)])
def test_pixels_show_the_region_at_that_3d_position(atlas, view):
    """Take visible pixels, compute their 3D point, and look the region up independently."""
    from scipy.spatial import cKDTree
    from encelux.render import label_weights, Part
    S = load_surface('fsaverage', 'pial', ao=False).L; lab = ex.load_atlas(atlas).lh; M = view_matrix(view, 'L'); P = S.v @ M.T; c = ((P.min(0) + P.max(0)) / 2)[:2]
    g = rasterize(P, S.f, 700, 700, 3.6, c); L = g.labels(lab, label_weights(Part(S.v, S.f, S.normals, None, None, lab, None, None)))[g.mask]; X = g.interp(S.v); d, i = cKDTree(S.v).query(X)
    r, q = np.nonzero(g.mask); xy = (X @ M.T)[:, :2]
    assert np.abs((xy[:, 0] - c[0]) * 3.6 + 349.5 - q).max() < 1e-3 and np.abs(349.5 - (xy[:, 1] - c[1]) * 3.6 - r).max() < 1e-3
    on = d < .15; assert on.sum() > 1000 and (L[on] == lab[i[on]]).mean() > .998
    assert (L == lab[i]).mean() > .93


def test_agrees_with_vtk():
    """Same view rendered by an unrelated renderer (VTK) with one flat colour per region."""
    vtk = pytest.importorskip('vtk'); from vtk.util import numpy_support as ns
    S = load_surface('fsaverage', 'pial', ao=False).L; lab = ex.load_atlas('dk').lh; f = S.f; l3 = lab[f]; pure = (l3 == l3[:, :1]).all(1); M = view_matrix('lateral', 'L'); P = S.v @ M.T; c = (P.min(0) + P.max(0)) / 2; n = 600; s = 3.1
    pd = vtk.vtkPolyData(); pt = vtk.vtkPoints(); pt.SetData(ns.numpy_to_vtk(P, deep=1)); pd.SetPoints(pt); ca = vtk.vtkCellArray(); ca.SetCells(len(f), ns.numpy_to_vtkIdTypeArray(np.c_[np.full(len(f), 3), f].ravel().astype(np.int64), deep=1)); pd.SetPolys(ca)
    col = np.zeros((len(f), 3), np.uint8); col[:, 0] = np.where(pure, l3[:, 0], 255); col[:, 1] = 200; pd.GetCellData().SetScalars(ns.numpy_to_vtk(col, deep=1)); m = vtk.vtkPolyDataMapper(); m.SetInputData(pd); a = vtk.vtkActor(); a.SetMapper(m); a.GetProperty().LightingOff()
    ren = vtk.vtkRenderer(); ren.AddActor(a); w = vtk.vtkRenderWindow(); w.SetOffScreenRendering(1); w.SetMultiSamples(0); w.SetSize(n, n); w.AddRenderer(ren); cam = ren.GetActiveCamera(); cam.ParallelProjectionOn(); cam.SetFocalPoint(*c); cam.SetPosition(c[0], c[1], c[2] + 500); cam.SetViewUp(0, 1, 0); cam.SetParallelScale(n / 2 / s); ren.ResetCameraClippingRange(); w.Render()
    g = vtk.vtkWindowToImageFilter(); g.SetInput(w); g.ReadFrontBufferOff(); g.Update(); im = ns.vtk_to_numpy(g.GetOutput().GetPointData().GetScalars()).reshape(n, n, -1)[::-1]
    if im[..., 1].max() == 0: pytest.skip('VTK cannot render off screen here')
    b = rasterize(P, f, n, n, s, c[:2]); mine = b.labels(lab); both = b.mask & (im[..., 1] == 200) & (im[..., 0] != 255)
    assert (b.mask == (im[..., 1] == 200)).mean() > .998 and (mine[both] == im[..., 0][both]).mean() > .995


def test_vertex_borders_never_move_a_vertex():
    from encelux.raster import corner_weights
    S = load_surface('fsaverage', 'pial', ao=False).L; lab = ex.load_atlas('schaefer1000').lh; _, W = corner_weights(S.f, lab); L = lab[S.f]; L = L[(L[:, 0] != L[:, 1]) | (L[:, 1] != L[:, 2])]
    for k in range(3): assert (L[np.arange(len(L)), W[:, k].argmax(1)] == L[:, k]).all()


def test_flat_style_colours_are_exact():
    x = np.linspace(-1, 1, 68); f = ex.plot_brain(x, 'dk', style='flat', dpi=150, vmin=-1, vmax=1, cmap='viridis', layout='lateral')
    from matplotlib import colormaps
    from matplotlib.colors import to_hex
    assert [r[4] for r in f.rows] == [to_hex(colormaps['viridis']((v + 1) / 2)) for v in x]
    for p in f.fig.axes[0].patches:
        g = p.get_gid() or ''
        if g.startswith('region_') and not g.endswith('_0'): assert to_hex(p.get_facecolor()) == f.rows[int(g.split('_')[2]) - 1][4]


def test_vector_paths_enclose_their_region():
    f = ex.plot_brain(np.arange(400.), 'schaefer400', style='flat', layout='lateral', dpi=100); t = f.tiles[0]; res = t.px_per_mm; bad = n = 0
    from scipy import ndimage as ndi
    for u in np.unique(t.labels[t.labels > 0]):
        m = ndi.binary_erosion(t.labels == u, iterations=4)
        if m.sum() < 20: continue
        p = t.extra['vec']['rp'].path(u, lambda q: q / res); r, c = np.nonzero(m); bad += (~p.contains_points(np.c_[c + .5, r + .5] / res)).sum(); n += len(r)
    assert n > 10000 and bad / n < .001


@pytest.mark.parametrize('name', [n for n, *_ in ALL if ex.load_atlas(n).lh is None])
def test_subcortex_side_and_volume(name):
    from encelux.figure import sub_parts
    a = ex.load_atlas(name); P = sub_parts(name)
    for i, r in enumerate(a.table):
        if r['hemi'] == 'B': continue
        p = P[r['hemi']]; v = p.v[p.lab == i + 1]; assert (np.median(v[:, 0]) < 0) == (r['hemi'] == 'L')
        f = p.f[p.lab[p.f[:, 0]] == i + 1]; vol = np.einsum('ij,ij->i', p.v[f[:, 0]], np.cross(p.v[f[:, 1]], p.v[f[:, 2]])).sum() / 6
        assert .80 < vol / r['volume_mm3'] < 1.2, (r['name'], vol, r['volume_mm3'])


@pytest.mark.skipif(not unc_path('01').exists(), reason='UNC atlas not imported')
def test_unc_labels_equal_fsaverage_labels():
    """UNC ships its own HCP-MMP labels: identical on every vertex proves the correspondence."""
    a = ex.load_atlas('hcpmmp'); L = a.vertex_labels(load_surface('unc-1', 'pial'))
    assert np.array_equal(L['L'], a.lh) and np.array_equal(L['R'], a.rh)


def test_files(tmp_path):
    f = ex.plot_brain(np.arange(68.), 'dk', dpi=100, layout='lateral')
    for e in ('png', 'svg', 'pdf', 'tif', 'jpg', 'html'): assert f.save(tmp_path / f'a.{e}').stat().st_size > 3000
    assert len(open(tmp_path / 'a_data.csv', encoding='utf-8-sig').readlines()) == 69


@pytest.mark.parametrize('atlas', ['dk', 'schaefer400', 'hcpmmp', 'brainnetome'])
@pytest.mark.parametrize('style,kw', [('flat', dict(relief=0., outline=0.)), ('studio', dict(shading=0.))])
def test_values_read_back_from_a_saved_png(tmp_path, atlas, style, kw):
    """Give every region a colour that encodes its number, save, and decode the file at known vertices."""
    from matplotlib.colors import ListedColormap
    from PIL import Image
    a = ex.load_atlas(atlas); n = len(a); k = np.arange(1, n + 1); cm = ListedColormap(np.c_[(k % 16 * 16 + 8) / 255, (k // 16 % 16 * 16 + 8) / 255, (k // 256 * 16 + 8) / 255], name='code')
    f = ex.plot_brain(k.astype(float), a, style=style, style_kw=kw, surface='inflated', cmap=cm, vmin=.5, vmax=n + .5, boundaries=False, colorbar=False, subcortex=False, layout='full', width_mm=179, dpi=250)
    f.save(tmp_path / 'a.png', save_data=False); q = (np.asarray(Image.open(tmp_path / 'a.png').convert('RGB')).astype(int) - 8) / 16; r = np.rint(q); im = np.where((np.abs(q - r) < .13).all(-1), r @ [1, 16, 256], -1); good = m = 0; seen = set()
    for t in f.tiles:
        X, Y, W, H = t.extra['box']
        for p in t.parts:
            P = p.v @ t.M.T; lab = {'L': a.lh, 'R': a.rh}[p.tag]; vis = (p.n @ t.M.T)[:, 2] > .3
            px, py = ((P[:, 0] - t.lo[0]) / t.size_mm[0] * W).astype(int), ((t.hi[1] - P[:, 1]) / t.size_mm[1] * H).astype(int); z = np.full((H // 4 + 1, W // 4 + 1), -1e9); np.maximum.at(z, (py // 4, px // 4), P[:, 2])
            for i in np.flatnonzero(vis & (lab > 0) & (P[:, 2] > z[py // 4, px // 4] - 1))[::5]:
                w = im[Y + py[i] - 1:Y + py[i] + 2, X + px[i] - 1:X + px[i] + 2]
                if w.min() == w.max() > 0: m += 1; ok = w[0, 0] == lab[i]; good += ok; seen.add(lab[i])
    assert m > 5000 and good / m > .999 and len(seen) > .95 * a.is_cortex.sum()


def test_seaborn_names_work():
    from encelux.palettes import get_cmap, viewer_maps
    for n in ('rocket', 'mako_r', 'flare', 'crest', 'icefire', 'vlag', 'RdBu_r', 'tab10'): assert get_cmap(n).N > 0
    from matplotlib import colormaps
    names = {k for v in viewer_maps().values() for k in v}; miss = {n for n in colormaps if not n.endswith('_r')} - names
    assert miss <= {'grey', 'gist_grey', 'gist_yerg', 'Grays'}


def test_medial_temporal_regions_are_whole_and_ordered():
    """Fusiform, entorhinal and parahippocampal are single patches in both hemispheres, in the right order front to back."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a = ex.load_atlas('dk'); S = load_surface('fsaverage', 'white', ao=False)
    for h, lab in (('L', a.lh), ('R', a.rh)):
        v, f = S[h].v, S[h].f; c = {}
        for r in ('fusiform', 'entorhinal', 'parahippocampal', 'temporalpole', 'lingual'):
            m = lab == a.names.index(f'{h}_{r}') + 1; e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]]); e = e[m[e].all(1)]
            _, k = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),) * 2), directed=False)
            assert np.bincount(k[m]).max() / m.sum() > .98, (h, r); c[r] = v[m].mean(0)
        assert c['temporalpole'][1] > c['entorhinal'][1] > c['parahippocampal'][1] > c['lingual'][1]
        assert abs(c['fusiform'][0]) > abs(c['parahippocampal'][0])


def test_glass_medial_wall_hides_the_far_cortex():
    """Nothing in the medial wall may depend on values: the far cortex showing through would look like subcortical data."""
    v = np.linspace(-1, 1, 68); im = []
    for x in (v, -v):
        t = ex.plot_brain(x, style='glass', layout='medial', dpi=100, vmin=-1, vmax=1, boundaries=False).tiles[0]; im.append(t.rgba)
    from scipy import ndimage as ndi
    wall = ndi.binary_erosion(t.labels == 0, iterations=2); assert wall.sum() > 500
    assert np.abs(im[0] - im[1])[wall].max() < 1e-9 and im[0][wall][:, 3].min() == 1


def test_subcortex_in_cortex_has_no_invalid_pixels():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning); f = ex.plot_subcortex(np.arange(len(ex.load_atlas('aseg')), dtype=float), 'aseg', cortex=True, dpi=150)
    assert all(np.isfinite(t.rgba).all() for t in f.tiles)


def test_every_listed_name_loads_itself():
    """0.1.0 read 'schaefer200_17n' as 'schaefer200': a listed name must load exactly that atlas."""
    for n, k, *_ in ex.list_atlases():
        a = ex.load_atlas(n); assert (a.name, len(a)) == (n, k)


@pytest.mark.parametrize('k', range(100, 1001, 100))
def test_schaefer_17_network_order(k):
    a7, a17 = ex.load_atlas(f'schaefer{k}'), ex.load_atlas(f'schaefer{k}_17n')
    for s in (f'Schaefer2018_{k}Parcels_17Networks_order', f'schaefer{k}x17', f'schaefer_{k}_17'): assert ex.load_atlas(s) is a17
    for s in (f'Schaefer2018_{k}Parcels_7Networks_order', f'schaefer{k}_7n', f'schaefer{k}x7', f'yeo{k}'): assert ex.load_atlas(s) is a7
    assert a7.names != a17.names and any('ContA' in n for n in a17.names)
    # the fsaverage labels and the authors' separate fs_LR labels must describe the same regions
    from encelux.atlases import _resample_fslr, _to_fslr
    for a in (a7, a17):
        r, w = _resample_fslr(a), _to_fslr(a.name)
        for h in 'LR': m = (r[h] > 0) & (w[h] > 0); assert (r[h][m] == w[h][m]).mean() > .85


def test_regions_mirror_each_other_and_leave_the_medial_wall_empty():
    """A source file can carry a wrong name (the Brodmann file did): same-named regions must sit at mirrored places."""
    from encelux.surfaces import fsaverage_arrays
    D = fsaverage_arrays()
    for n in ('dk', 'destrieux', 'hcpmmp', 'brainnetome', 'brodmann', 'yeo7', 'yeo17'):
        a = ex.load_atlas(n); c = {}
        for i, r in enumerate(a.table):
            if r.get('structure', 'cortex') != 'cortex': continue
            h = {'L': 'lh', 'R': 'rh'}[r['hemi']]; m = getattr(a, h) == i + 1; c[r['hemi'], r['label']] = D[f'{h}_white'][m].mean(0) * [1 if h == 'rh' else -1, 1, 1]
            assert m.sum() < 5000 or (m & ~D[f'{h}_cortex']).sum() < .4 * m.sum(), (n, r['name'])
        assert {k for h, k in c if h == 'L'} == {k for h, k in c if h == 'R'}
        for (h, k), v in c.items(): assert np.linalg.norm(v - c['R', k]) < 25, (n, k)
