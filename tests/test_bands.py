"""Shading in bands must not change the picture, and must keep memory small."""
import subprocess
import sys

import numpy as np
import pytest

import encelux as bl
from encelux import render


@pytest.mark.parametrize('kw', [dict(), dict(opacity=.5), dict(style='holo'), dict(boundary_width=6), dict(significant=np.arange(68) % 5 == 0, sig_style='outline')])
def test_bands_do_not_change_the_picture(monkeypatch, kw):
    def draw(px):
        monkeypatch.setattr(render, 'BAND_PX', px)
        return bl.plot_brain(np.linspace(-1, 1, 68), layout='lateral', dpi=150, **kw).tiles
    for a, b in zip(draw(10 ** 9), draw(20_000)):
        assert np.abs(a.rgba - b.rgba).max() < 1e-9 and (a.labels == b.labels).all()


@pytest.mark.skipif(sys.platform == 'win32', reason='needs resource')
def test_large_view_memory():
    code = ("import resource, sys, encelux as bl; bl.plot_brain(None, 'dk', layout=[['both-dorsal']], colorbar=None, dpi=600); "
            "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == 'darwin' else 2 ** 20))")
    assert float(subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout) < 2
