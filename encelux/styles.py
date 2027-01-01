"""Look of the rendering. Every number can be overridden: plot_brain(..., style='studio', style_kw=dict(rim=.5))."""
from __future__ import annotations

import numpy as np

BASE = dict(
    vector=False, background='white', ink='#262626', surface='#E9E7E4', wall='#DEDCD9', nan='#C9CBCF',
    ambient=.62, key=.50, key_dir=(-.35, .55, .76), wrap=.35, ao=.62, ao_gamma=1.15, tint=(0, 0, 0),
    spec=.10, gloss=30, coat=0., rim=0., rim_color=(1, 1, 1), rim_power=3., soft_shadow=0., sss=0.,
    sulc=.22, outline=.0, outline_color='#262626', border=.5, border_color='#FFFFFF', border_alpha=.85, glow=0., shell=None, wall_solid=True,
    contrast=1., saturation=1., ground=0., relief=0., lines=False, filmic=0., unlit=False, shading=1.,
    data_sulc=.25, smooth_spec=.25, smooth_ao=.35)

STYLES = {
    # clean publication default: soft light, faithful colours
    'studio': dict(ao=.52, shading=.8),
    'matte': dict(spec=0., key=.38, ambient=.72, ao=.42, shading=.7, border_color='#FFFFFF'),
    # Cycles-like: large area light with real soft shadows, subsurface falloff, clear coat, ground shadow
    'blender': dict(background='#F3F2F0', ambient=.44, key=.78, key_dir=(-.50, .62, .60), wrap=.18, ao=.92, ao_gamma=1.35, spec=.16, gloss=18,
                    coat=.34, soft_shadow=.62, sss=.55, rim=.22, rim_color=(.86, .93, 1), rim_power=2.6, ground=.42, filmic=.5, border_color='#FFFFFF',
                    border_alpha=.55, sulc=.18, surface='#EDE8E3', saturation=1.08),
    # translucent shell with saturated data; the medial wall stays solid, or the far side of the cortex would show where the subcortex is
    'glass': dict(background='#FFFFFF', surface='#E3E5E8', nan='#DADDE1', wall='#DEDCD9', ambient=.66, key=.42, spec=.35, gloss=60, coat=.35, rim=.40,
                  rim_color=(.55, .78, 1), rim_power=2.2, ao=.5, shell=.30, border_color='#FFFFFF', border_alpha=.7),
    # dark hologram: light comes from the data and the rim
    'holo': dict(background='#070B14', ink='#D6E2F0', surface='#16263C', nan='#14233A', wall='#101C2E', ambient=.52, key=.34, spec=.25, gloss=40, coat=.2, rim=.95,
                 rim_color=(.20, .75, 1), rim_power=2.4, ao=.78, border_color='#8FE9FF', border_alpha=.95, border=.45, glow=.9, sulc=.3, saturation=1.1),
    'midnight': dict(background='#0E1116', ink='#E4E7EB', surface='#3A3F47', nan='#343941', wall='#2A2E35', ambient=.56, key=.52, spec=.18, rim=.30,
                     rim_color=(.75, .85, 1), ao=.8, border_color='#0E1116', border_alpha=.8),
    # vector styles: every region is one editable path
    'flat': dict(vector=True, border=.35, border_color='#FFFFFF', border_alpha=1, outline=.5, relief=.10),
    'ink': dict(vector=True, surface='#FFFFFF', nan='#FFFFFF', wall='#FFFFFF', border=.45, border_color='#262626', border_alpha=1, outline=.8, relief=.9, lines=True),
    'blueprint': dict(vector=True, background='#0B2A4A', ink='#DCEBFA', surface='#0F355C', nan='#0F355C', wall='#0D2F52', border=.35, border_color='#A9D3FA',
                      border_alpha=.95, outline=.7, outline_color='#EAF5FF', relief=.6, lines=True),
}


def get_style(name, **kw):
    if isinstance(name, dict): kw = {**{k: v for k, v in name.items() if k != 'base'}, **kw}; name = name.get('base', 'studio')
    if name not in STYLES: raise ValueError(f'unknown style {name!r}; use one of {", ".join(STYLES)}')
    s = {**BASE, **STYLES[name], 'name': name}
    if s['outline'] and 'outline_color' not in STYLES[name]: s['outline_color'] = s['ink']
    bad = set(kw) - set(s)
    if bad: raise ValueError(f'unknown style option(s) {sorted(bad)}; available: {", ".join(sorted(BASE))}')
    return {**s, **kw}


def srgb2lin(c):
    c = np.asarray(c, float); return np.where(c <= .04045, c / 12.92, ((np.maximum(c, 0) + .055) / 1.055) ** 2.4)


def lin2srgb(c):
    c = np.clip(c, 0, 1); return np.where(c <= .0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)


def shade(rgb, N, ao, st, shadow=None, emissive=None):
    """Light a set of pixels. ``rgb`` sRGB base colour, ``N`` camera-space normals.

    The light is normalised so that a surface facing the viewer with an open sky
    keeps exactly its colour-map colour; relief comes from departures from that.
    """
    if st['unlit']: return np.asarray(rgb, float)      # colour-map colours, no light at all
    k = np.asarray(st['key_dir'], float); k = k / np.linalg.norm(k)
    z = np.clip(N[:, 2], 0, 1); w = st['wrap']
    dif = lambda nk: np.clip((nk + w) / (1 + w), 0, None)
    a = 1 - st['ao'] * (1 - np.clip(ao, 0, 1) ** st['ao_gamma'])
    sky = .86 + .14 * N[:, 1]
    sh = 1 if shadow is None else 1 - st['soft_shadow'] * (1 - shadow)
    light = st['ambient'] * a * sky + st['key'] * dif(N @ k) * sh * (.35 + .65 * a)
    ref = st['ambient'] * .86 + st['key'] * dif(k[2])
    light = light / ref
    base = srgb2lin(rgb)
    if st['saturation'] != 1:
        g = base @ [.2126, .7152, .0722]; base = np.clip(g[:, None] + st['saturation'] * (base - g[:, None]), 0, 1)
    if st['sss']:        # light that has travelled through tissue comes out warmer and fills the shadows
        t = np.clip(1 - light, 0, 1)[:, None] * st['sss']
        c = base * light[:, None] + t * base * np.array([.36, .30, .28])
    else: c = base * light[:, None]
    H = k + [0, 0, 1]; H = H / np.linalg.norm(H); nh = np.clip(N @ H, 0, 1)
    # tint the broad highlight with the surface colour, so blue never turns purple
    hl = (st['spec'] * nh ** st['gloss'] * a * (sh if shadow is not None else 1))[:, None]; c = c + hl * (.25 + 1.5 * base)
    if st['coat']:       # clear coat: sharp highlight plus a softbox reflection
        F = .04 + .96 * (1 - z) ** 5; R = 2 * z[:, None] * N - [0, 0, 1]
        box = np.clip((R[:, 1] - .45) / .4, 0, 1) * np.clip(1 - np.abs(R[:, 0] + .1) / .9, 0, 1)
        c = c + (st['coat'] * (nh ** 220 * .55 + (F * .55 + .035) * box) * a)[:, None]
    if st['rim']:
        c = c + (st['rim'] * (1 - z) ** st['rim_power'] * (.35 + .65 * a))[:, None] * np.asarray(st['rim_color'], float)
    if emissive is not None: c = c + emissive
    if st['filmic']:     # soft shoulder: highlights roll off instead of clipping
        f = np.where(c > .7, .7 + .3 * (1 - np.exp(-(c - .7) / .3)), c); c = (1 - st['filmic']) * c + st['filmic'] * f
    c = lin2srgb(c); w = st['shading']
    return c if w == 1 else (1 - w) * np.asarray(rgb, float) + w * c
