"""Inputs that could give a wrong picture without an error."""
import json
import re

import numpy as np
import pytest
from matplotlib.colors import BoundaryNorm, LogNorm, Normalize, TwoSlopeNorm

import encelux as ex
from encelux.cli import read_values

K = dict(dpi=50, layout='lateral'); X = np.linspace(-.2, .6, 68); A = ex.load_atlas('dk')


def ticks(f): a = f.fig.axes[-1]; return [t.get_text() for t in a.get_yticklabels()]


def test_tables_are_aligned_by_index():
    pd = pytest.importorskip('pandas'); s = pd.Series(X)
    for v in (s.sort_values(ascending=False), {i + 1: X[i] for i in reversed(range(68))}, pd.DataFrame({'d': X}, index=A.names).sample(frac=1, random_state=0), pd.concat([s[:34].reset_index(drop=True), s[34:].reset_index(drop=True)])):
        assert np.array_equal(A.align(v), X)
    with pytest.raises(ValueError): A.align(pd.Series(X, index=np.arange(5, 73)[::-1]))
    with pytest.raises(ValueError): A.align(pd.DataFrame({'a': X, 'b': X}))


def test_hemi_spellings_keep_the_colour_range():
    for h in ('L', 'lh', 'left'): f = ex.plot_brain(X, hemi=h, symmetric=True, **K); assert f.meta['vmax'] == pytest.approx(np.abs(X[:34]).max()) and len(f.tiles) == 1
    assert ex.plot_brain(X, hemi='both', symmetric=True, **K).meta['vmax'] == .6
    with pytest.raises(ValueError): ex.plot_brain(X, hemi='x', **K)


def test_middle_colour_is_zero():
    f = ex.plot_brain(X, **K); assert (f.meta['vmin'], f.meta['vmax']) == (-.6, .6)            # signed data, no colour map given
    f = ex.plot_brain(X + .3, center=0, cmap='RdBu_r', **K); assert f.meta['vmin'] == -f.meta['vmax']
    with pytest.warns(UserWarning, match='outside'): ex.plot_brain(X + .3, center=0, vmin=.1, cmap='RdBu_r', **K)


def page(f): return json.loads(re.search(r'application/json">(.*?)</script>', f._html().text, re.S)[1].replace('<\\/', '</'))


@pytest.mark.parametrize('norm,v', [(None, X), (TwoSlopeNorm(0, -.2, .6), X), (LogNorm(.01, 10), np.geomspace(.01, 10, 68)), (BoundaryNorm([-.2, 0, .2, .6], 256), X), (Normalize(), X)])
def test_html_has_the_colours_of_the_figure(norm, v):
    import base64
    f = ex.plot_brain(v, norm=norm, cmap='RdBu_r', center=0 if norm is None else None, **K); D = page(f); lo, hi, c = D['vmin'], D['vmax'], D['center']
    m = next(np.frombuffer(base64.b64decode(g[D['cmap']]), np.uint8).reshape(-1, 3) for g in D['cmaps'].values() if D['cmap'] in g) / 255; n = len(m)
    t = (v - lo) / (hi - lo) if c is None else np.where(v < c, .5 * (v - lo) / (c - lo), .5 + .5 * (v - c) / (hi - c)); i = np.clip((t * n).astype(int), 0, n - 1)
    assert np.abs(m[n - 1 - i if D['reverse'] else i] - f.lut[1:, :3]).max() < .03


def test_colour_bar_labels():
    with pytest.warns(UserWarning, match='left out'): assert ticks(ex.plot_brain(X, vmin=-.5, vmax=.5, cbar_ticks=[-1, 0, 1], **K)) == ['0']
    assert ticks(ex.plot_brain(X, vmin=1.04, vmax=10.5, **K)) == ['1.04', '5.8', '10.5'] and ticks(ex.plot_brain(X, vmin=0, vmax=200, **K)) == ['0', '100', '200']


def test_region_colours():
    i = A.names.index('L_insula'); red = (1, 0, 0)
    for k in ('L_insula', 'lh_insula', 'ctx-lh-insula'): f = ex.plot_brain(colors={k: 'red'}, **K); assert tuple(f.lut[i + 1, :3]) == red and (f.lut[1:, :3] == red).all(1).sum() == 1
    f = ex.plot_brain(colors={'insula': 'red'}, **K); assert (f.lut[1:, :3] == red).all(1).sum() == 2
    with pytest.raises(KeyError): ex.plot_brain(colors={'L_insulla': 'red'}, **K)
    with pytest.raises(ValueError): ex.plot_brain(colors=['red'] * 5, **K)
    ex.plot_subcortex(colors={'L_caudate': 'red'}, dpi=50)


def test_user_atlas_with_a_bundled_name():
    l = np.where(A.lh > 0, 35 - A.lh, 0); r = np.where(A.rh > 0, 103 - A.rh, 0); S = ex.load_surface('fslr32k', ao=False)
    a, b = (ex.Atlas.from_arrays(l, r, name=n).vertex_labels(S) for n in ('dk', 'mine')); assert np.array_equal(a['L'], b['L']) and np.array_equal(a['R'], b['R'])


def test_equal_vertex_count_is_not_the_same_mesh(tmp_path):
    from nibabel.freesurfer import write_geometry
    S = ex.load_surface('fsaverage5', ao=False); p = np.random.default_rng(0).permutation(10242); q = np.argsort(p)
    for n, g in (('same', lambda m: (m.v, m.f)), ('other', lambda m: (m.v[p], q[m.f]))):
        for h in 'LR': write_geometry(tmp_path / f'{h}.{n}', *g(S[h]))
        assert ex.load_surface((tmp_path / f'L.{n}', tmp_path / f'R.{n}'), ao=False).mesh == {'same': 'fsaverage5', 'other': 'custom'}[n]
    with pytest.raises(ValueError): ex.surface_to_surface({'L': np.zeros(163842), 'R': np.zeros(163842)}, 'fsaverage5', 'fslr32k')


def test_border_weights_follow_the_corner_order():
    from encelux.render import label_weights
    from encelux.raster import corner_weights
    from types import SimpleNamespace as N
    f = ex.load_surface('fsaverage5', ao=False).L.f; lab = A.lh[:10242]
    for g in (f, f[:, ::-1]): assert np.array_equal(label_weights(N(f=g, lab=lab))[1], corner_weights(g, lab)[1])


def test_panels_share_the_drawn_range():
    S = ex.load_surface('fsaverage', ao=False); v = {h: np.where(S[h].cortex, 1., 100.) for h in 'LR'}; v['L'][np.flatnonzero(S.L.cortex)[:9]] = 2
    assert float(ticks_x(ex.plot_many([v, v], dpi=50, layout='lateral'))[-1]) == 2       # values on the medial wall are not drawn
    f = ex.plot_many([dict(values=X), dict(values=X, pvalues=np.full(68, .01))], dpi=50, layout='lateral'); assert {len(r) for r in f.rows} == {len(f.header)} and f.header[-2:] == ['P', 'significant']
    assert ticks_x(ex.plot_many([X, X], dpi=50, layout='lateral', norm=Normalize(-5, 5)))[-1] == '5'


def ticks_x(f): return [t.get_text() for t in f.fig.axes[-1].get_xticklabels()]


def test_significance_marks():
    with pytest.raises(ValueError): ex.plot_brain(X, significant=np.ones(68), sig_style='stars', **K)
    with pytest.warns(UserWarning, match='too small or hidden'): ex.plot_brain(X, significant=np.ones(68), sig_style='star', **K)


def test_one_hemisphere_of_vertex_data():
    f = ex.plot_brain({'L': np.ones(10242)}, **K); assert {r[0] for r in f.rows} == {'L'}


def test_cli_tables(tmp_path):
    def rd(t, **k): p = tmp_path / 'v.csv'; p.write_text(t); return read_values(p, **k)
    assert rd('L_insula,0.3\nR_insula,NA\n') == pytest.approx({'L_insula': .3, 'R_insula': np.nan}, nan_ok=True)            # no header: the first row is data
    assert rd('region,value\nL_insula,0.3\n') == rd(',d\nL_insula,0.3\n') == rd('name,p,d\nL_insula,1,0.3\n', column='d') == {'L_insula': .3}
    assert list(rd('d\n1\n2\n')) == list(rd('1\n2\n')) == [1, 2]
    for t in ('region,value\nL_insula,"0,3"\n', 'region,value\nL_insula,1\nL_insula,2\n', 'a,b,c\nx,1,2\n'):
        with pytest.raises(SystemExit): rd(t)


def test_interactive_flat_map_is_finite():
    import base64, gzip
    m = json.loads(re.search(r'application/json">(.*?)</script>', ex.plot_interactive(X, surface='flat').text, re.S)[1].replace('<\\/', '</'))
    assert np.isfinite(m['extent']) and all(np.isfinite(q['scale']) and np.ptp(np.frombuffer(gzip.decompress(base64.b64decode(q['pos'][0])), '<i2').astype(int)) > 1000 for q in m['meshes'])


def test_coarse_flat_maps_do_not_span_the_cuts():
    for m in ('fsaverage5', 'fsaverage6'):
        S = ex.load_surface(m, 'flat', ao=False)
        for h in 'LR': e = np.linalg.norm(S[h].v[S[h].f[:, 0]] - S[h].v[S[h].f[:, 1]], axis=1); assert e.max() < 5 * np.median(e)
