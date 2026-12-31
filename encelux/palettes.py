"""Perceptually ordered colour maps, registered with matplotlib under their names."""
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap

MAPS = {
    'lux_div': ['#16325C', '#2F6694', '#6FA3C4', '#BCD5E2', '#F4F1EC', '#F3C9B1', '#E08D6D', '#B8443F', '#6E1423'],
    'lux_seq': ['#F6EFE6', '#F3D2A8', '#EBA57B', '#D9705F', '#B0415E', '#772A5F', '#3B1A4A'],
    'lux_ice': ['#0B1B33', '#123F6B', '#1C74A6', '#3FAFC9', '#98DCD9', '#F1FBF4'],
    'lux_teal': ['#F3F7F3', '#C6E3D8', '#8ACABD', '#4AA6A3', '#247C85', '#165264', '#0D2C40'],
    'lux_neon': ['#1B2CC1', '#3E7BFA', '#38D6E8', '#E9FBFF', '#FFB86B', '#FF5C7A', '#C4167F'],
}
for _n, _c in MAPS.items():
    _m = LinearSegmentedColormap.from_list(_n, _c, 512)
    for _q in (_m, _m.reversed()):
        if _q.name not in colormaps: colormaps.register(_q)
