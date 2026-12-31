"""The HTML viewer must name the same region as Python at the same screen position."""
import shutil

import numpy as np
import pytest

import encelux as bl
from encelux.raster import rasterize, view_matrix
from encelux.surfaces import load_surface


def test_hover_matches_python(tmp_path):
    pw = pytest.importorskip('playwright.sync_api'); exe = shutil.which('google-chrome') or shutil.which('chromium')
    if not exe: pytest.skip('no Chrome')
    a = bl.load_atlas('schaefer100'); bl.plot_interactive(np.arange(100.), 'schaefer100').save(tmp_path / 'v.html'); W, H = 1000, 700
    S = load_surface('fsaverage6', 'pial'); both = np.concatenate([load_surface('fsaverage', 'pial')[h].v for h in 'LR']); c = (both.min(0) + both.max(0)) / 2; c[0] = 0; good = n = 0
    with pw.sync_playwright() as p:
        b = p.chromium.launch(executable_path=exe, args=['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--no-sandbox']); g = b.new_page(viewport=dict(width=W, height=H)); g.goto(f'file://{tmp_path}/v.html')
        g.wait_for_function('document.body.dataset.ready', timeout=60000)
        for view, ae, h in (('lateral', (-90, 0), 'L'), ('lateral', (90, 0), 'R'), ('medial', (90, 0), 'L'), ('dorsal', (0, 89.9), 'L')):
            g.evaluate(f'encelux.setView({ae[0]},{ae[1]},"{h}")'); side = g.evaluate("(document.getElementById('panel').offsetWidth+14)/document.getElementById('c').clientWidth")
            ex = g.evaluate("JSON.parse(document.getElementById('d').textContent).extent"); s = min(W * (1 - side) / (2.12 * ex), H / (1.95 * ex)); P = (S[h].v - c) @ view_matrix(view, h).T
            G = rasterize(P, S[h].f, W, H, s, (side * W / 2 / s, 0)); L = G.labels(a.vertex_labels(S)[h])
            rng = np.random.default_rng(1); r, q = np.nonzero(G.mask); i = rng.choice(len(r), 60, replace=False)
            for y, x in zip(r[i], q[i]): n += 1; good += g.evaluate(f'encelux.pickAt({x + .5},{y + .5})') == L[y, x] or (g.evaluate(f'encelux.pickAt({x + .5},{y + .5})') == 0 and L[y, x] == 0)
        b.close()
    assert good / n > .97, (good, n)
