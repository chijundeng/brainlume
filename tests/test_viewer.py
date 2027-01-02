"""The HTML viewer must name the same region as Python at the same screen position."""
import shutil

import numpy as np
import pytest

import encelux as ex
from encelux.raster import rasterize, view_matrix
from encelux.surfaces import load_surface


def test_hover_matches_python(tmp_path):
    pw = pytest.importorskip('playwright.sync_api'); exe = shutil.which('google-chrome') or shutil.which('chromium')
    if not exe: pytest.skip('no Chrome')
    a = ex.load_atlas('schaefer100'); ex.plot_interactive(np.arange(100.), 'schaefer100').save(tmp_path / 'v.html'); W, H = 1000, 700
    S = load_surface('fsaverage6', 'pial'); both = np.concatenate([load_surface('fsaverage', 'pial')[h].v for h in 'LR']); c = (both.min(0) + both.max(0)) / 2; c[0] = 0; good = n = 0
    with pw.sync_playwright() as p:
        b = p.chromium.launch(executable_path=exe, args=['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--no-sandbox']); g = b.new_page(viewport=dict(width=W, height=H)); g.goto(f'file://{tmp_path}/v.html')
        g.wait_for_function('document.body.dataset.ready', timeout=60000)
        for view, ae, h in (('lateral', (-90, 0), 'L'), ('lateral', (90, 0), 'R'), ('medial', (90, 0), 'L'), ('dorsal', (0, 89.9), 'L')):
            g.evaluate(f'encelux.setView({ae[0]},{ae[1]},"{h}")'); side = g.evaluate("(document.getElementById('panel').offsetWidth+14)/document.getElementById('c').clientWidth")
            ext = g.evaluate("JSON.parse(document.getElementById('d').textContent).extent"); s = min(W * (1 - side) / (2.12 * ext), H / (1.95 * ext)); P = (S[h].v - c) @ view_matrix(view, h).T
            G = rasterize(P, S[h].f, W, H, s, (side * W / 2 / s, 0)); L = G.labels(a.vertex_labels(S)[h])
            rng = np.random.default_rng(1); r, q = np.nonzero(G.mask); i = rng.choice(len(r), 60, replace=False)
            for y, x in zip(r[i], q[i]): n += 1; good += g.evaluate(f'encelux.pickAt({x + .5},{y + .5})') == L[y, x] or (g.evaluate(f'encelux.pickAt({x + .5},{y + .5})') == 0 and L[y, x] == 0)
        b.close()
    assert good / n > .97, (good, n)


def test_web_colours_equal_matplotlib(tmp_path):
    """Every colour map in the menu, plain and flipped, against matplotlib."""
    pw = pytest.importorskip('playwright.sync_api'); exe = shutil.which('google-chrome') or shutil.which('chromium')
    if not exe: pytest.skip('no Chrome')
    from matplotlib import colormaps
    ex.plot_interactive(np.linspace(-2, 3, 68), 'dk', cmap='vlag_r').save(tmp_path / 'v.html'); x = np.linspace(-1.99, 2.99, 41); worst = 0; n = 0
    with pw.sync_playwright() as p:
        b = p.chromium.launch(executable_path=exe, args=['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--no-sandbox']); g = b.new_page(); g.goto(f'file://{tmp_path}/v.html'); g.wait_for_function('document.body.dataset.ready', timeout=60000)
        assert g.evaluate("[document.getElementById('cm').value, document.getElementById('rv').getAttribute('aria-pressed')]") == ['vlag', 'true']
        get = lambda: np.array(g.evaluate('v => v.map(encelux.colorOf)', x.tolist())); g.click('#rv')
        # painted pixels, lighting off: the colour on screen is matplotlib's colour for that region
        g.select_option('#cm', 'viridis'); g.evaluate("document.getElementById('li').value=0;document.getElementById('bw').value=0;encelux.setView(-90,0,'L')"); names = ex.load_atlas('dk').names; k = 0
        for px, py in [(x, y) for x in range(150, 700, 40) for y in range(200, 520, 40)]:
            u, c = g.evaluate('''([x, y]) => {const u = encelux.pickAt(x, y), v = document.getElementById('c'), t = document.createElement('canvas'), r = v.width / v.clientWidth; t.width = v.width; t.height = v.height; encelux.frame(0);
                const q = t.getContext('2d'); q.drawImage(v, 0, 0); return [u, [...q.getImageData(Math.floor(x * r), Math.floor(y * r), 1, 1).data]]}''', [px, py])
            if u > 0 and c[3] == 255: k += 1; assert np.abs(np.array(c[:3]) - colormaps['viridis'](np.linspace(0, 1, 68)[u - 1])[:3] @ (np.eye(3) * 255)).max() <= 3, (names[u - 1], c)
        assert k > 30
        for flip in ('', '_r'):
            for m in g.evaluate("[...document.getElementById('cm').options].map(o => o.value)"):
                g.select_option('#cm', m); ref = colormaps[m + flip]((x + 2) / 5)[:, :3] * 255; worst = max(worst, np.abs(get() - ref).max()); n += 1
            g.click('#rv')
        b.close()
    assert n > 180 and worst <= 1, (n, worst)
