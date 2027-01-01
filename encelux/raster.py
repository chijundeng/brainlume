"""Exact orthographic rasteriser (pure numpy, no OpenGL).

For every pixel it returns *which triangle* is visible and the barycentric
position inside it.  Colours are looked up afterwards from the vertex labels, so
a pixel can only ever show the data of the anatomical location it depicts.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

# view -> (right, up) unit vectors in RAS; the camera looks along -(right x up)
VIEWS = {
    'left':      ((0, -1, 0), (0, 0, 1)),
    'right':     ((0, 1, 0), (0, 0, 1)),
    'dorsal':    ((1, 0, 0), (0, 1, 0)),
    'ventral':   ((-1, 0, 0), (0, 1, 0)),
    'anterior':  ((-1, 0, 0), (0, 0, 1)),
    'posterior': ((1, 0, 0), (0, 0, 1)),
}


def view_matrix(view, hemi='L'):
    """3x3 matrix whose rows are screen-right, screen-up and towards-camera.

    ``view`` is lateral/medial/dorsal/ventral/anterior/posterior, or an
    ``(azimuth, elevation)`` pair in degrees (0, 0 = from the front,
    azimuth +90 = from the subject's right side).
    """
    if isinstance(view, (tuple, list)):
        az, el = np.deg2rad(view)
        d = np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
        up = np.array([0, 0, 1.0]) if abs(d[2]) < .999 else np.array([0, 1.0, 0])
        r = np.cross(up, d); r /= np.linalg.norm(r)
        return np.stack([r, np.cross(d, r), d])
    if view == 'lateral': view = 'left' if hemi == 'L' else 'right'
    elif view == 'medial': view = 'right' if hemi == 'L' else 'left'
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; use lateral, medial, {', '.join(VIEWS)} or (azimuth, elevation)")
    r, u = (np.array(x, float) for x in VIEWS[view])
    return np.stack([r, u, np.cross(r, u)])


@dataclass
class GBuffer:
    face: np.ndarray    # (H, W) triangle index, -1 = background
    depth: np.ndarray   # (H, W) mm towards the camera, -inf = background
    faces: np.ndarray
    px_per_mm: float
    xy: np.ndarray      # (n, 2) vertex positions in pixels (x right, y down)
    row0: int = 0       # first image row held here (bands, see ``rows``)

    def rows(self, a, b):
        """The image rows ``a`` to ``b`` as their own buffer, without copying."""
        return GBuffer(self.face[a:b], None if self.depth is None else self.depth[a:b], self.faces, self.px_per_mm, self.xy, self.row0 + a)

    @cached_property
    def mask(self):
        return self.face >= 0

    @cached_property
    def weights(self):
        """(n visible pixels, 3) barycentric weights of the 3 corners."""
        r, c = np.nonzero(self.mask); f = self.faces[self.face[r, c]]; r = r + self.row0
        X, Y = self.xy[:, 0][f], self.xy[:, 1][f]
        A = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
        w0 = ((X[:, 1] - c) * (Y[:, 2] - r) - (X[:, 2] - c) * (Y[:, 1] - r)) / A
        w1 = ((X[:, 2] - c) * (Y[:, 0] - r) - (X[:, 0] - c) * (Y[:, 2] - r)) / A
        return np.clip(np.stack([w0, w1, 1 - w0 - w1], 1).astype(np.float32), 0, 1)

    def interp(self, x):
        """Barycentric interpolation of a per-vertex array at every visible pixel."""
        m = self.mask
        f = self.faces[self.face[m]]
        b = self.weights
        x = np.asarray(x, float)
        return np.einsum('ij,ij...->i...', b, x[f])

    def labels(self, lab, weights=None):
        """Label at every pixel: the label holding most barycentric weight.

        Inside a one-label triangle this is that label; in a mixed triangle the
        border runs between the vertices. ``weights`` (see :func:`corner_weights`)
        places it by the wider neighbourhood, which removes the triangle zigzag.
        """
        m = self.mask
        out = np.zeros(self.face.shape, np.int32) - 1
        t = self.face[m]
        L = np.asarray(lab)[self.faces[t]]
        b = self.weights
        res = L[:, 0].copy()
        mix = np.flatnonzero((L[:, 0] != L[:, 1]) | (L[:, 1] != L[:, 2]))
        if len(mix):
            l, q = L[mix], b[mix]
            if weights is None: w = np.stack([(q * (l == l[:, [k]])).sum(1) for k in range(3)], 1)
            else:
                pos, W = weights; w = np.einsum('ij,ijk->ik', q, W[pos[t[mix]]])
            res[mix] = l[np.arange(len(l)), w.argmax(1)]
        out[m] = res
        return out


def rasterize(P, faces, width, height, px_per_mm, center, cull=True, far=False):
    """Rasterise camera-space points ``P`` (right, up, towards) in mm.

    ``far=True`` keeps the farthest surface instead of the nearest one (used for
    see-through rendering).
    """
    W, H = int(width), int(height)
    faces = np.asarray(faces)
    x = (P[:, 0] - center[0]) * px_per_mm + W / 2 - .5
    y = H / 2 - .5 - (P[:, 1] - center[1]) * px_per_mm
    z = -P[:, 2] if far else P[:, 2]
    tx, ty, tz = x[faces], y[faces], z[faces]
    area = (tx[:, 1] - tx[:, 0]) * (ty[:, 2] - ty[:, 0]) - (tx[:, 2] - tx[:, 0]) * (ty[:, 1] - ty[:, 0])
    ok = np.isfinite(area) & (np.abs(area) > 1e-12)
    if cull:                         # y points down on screen: front faces have area < 0
        ok &= (area > 0) if far else (area < 0)
    x0 = np.ceil(tx.min(1) - 1e-9); x1 = np.floor(tx.max(1) + 1e-9)
    y0 = np.ceil(ty.min(1) - 1e-9); y1 = np.floor(ty.max(1) + 1e-9)
    ok &= (x1 >= x0) & (y1 >= y0) & (x1 >= 0) & (y1 >= 0) & (x0 < W) & (y0 < H)
    idx = np.flatnonzero(ok)
    zbuf = np.full(W * H, -np.inf); face = np.full(W * H, -1, np.int32)
    if len(idx):
        size = np.maximum(x1[idx] - x0[idx], y1[idx] - y0[idx]).astype(int) + 1
        cls = np.where(size <= 8, size, 2 ** np.ceil(np.log2(np.maximum(size, 1))).astype(int))
        for s in np.unique(cls):
            ids = idx[cls == s]
            oy, ox = (g.ravel() for g in np.mgrid[0:s, 0:s])
            step = max(1, int(5e5 // (s * s)))
            for k in range(0, len(ids), step):
                t = ids[k:k + step]
                px = x0[t][:, None] + ox; py = y0[t][:, None] + oy
                X, Y, A = tx[t], ty[t], area[t][:, None]
                w0 = ((X[:, 1:2] - px) * (Y[:, 2:3] - py) - (X[:, 2:3] - px) * (Y[:, 1:2] - py)) / A
                w1 = ((X[:, 2:3] - px) * (Y[:, 0:1] - py) - (X[:, 0:1] - px) * (Y[:, 2:3] - py)) / A
                w2 = 1 - w0 - w1
                e = -1e-9
                r, c = np.nonzero((w0 >= e) & (w1 >= e) & (w2 >= e) & (px >= 0) & (py >= 0) & (px < W) & (py < H))
                pix = (py[r, c] * W + px[r, c]).astype(np.int64)
                Z = tz[t]
                zz = w0[r, c] * Z[r, 0] + w1[r, c] * Z[r, 1] + w2[r, c] * Z[r, 2]
                np.maximum.at(zbuf, pix, zz)
                keep = zz == zbuf[pix]         # nearest so far; later triangles may still replace it
                face[pix[keep]] = t[r[keep]]
    depth = -zbuf if far else zbuf
    if far: depth[face < 0] = -np.inf
    return GBuffer(face.reshape(H, W), depth.reshape(H, W), faces, px_per_mm, np.stack([x, y], 1))


def corner_weights(faces, lab):
    """Per mixed triangle: weight of each corner's label at each corner (n, corner, label-of-corner).

    A vertex gives half its weight to its own label and shares the other half
    among its neighbours' labels. Its own label therefore always wins at the
    vertex itself: borders become smooth but no vertex changes region.
    """
    from scipy import sparse
    lab = np.asarray(lab); L = lab[faces]; mix = np.flatnonzero((L[:, 0] != L[:, 1]) | (L[:, 1] != L[:, 2]))
    pos = np.full(len(faces), -1, np.int64); pos[mix] = np.arange(len(mix))
    if not len(mix): return pos, np.zeros((0, 3, 3))
    n = len(lab); e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]])
    A = sparse.csr_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 1])), shape=(n, n)); A.data[:] = 1
    A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    S = (.501 * sparse.identity(n) + .499 * (.5 * A + .5 * (A @ A))) @ sparse.csr_matrix((np.ones(n), (np.arange(n), lab)), shape=(n, lab.max() + 1)); S = S.tocsr()
    f, l = faces[mix], L[mix]
    W = np.stack([np.stack([np.asarray(S[f[:, i], l[:, k]]).ravel() for k in range(3)], 1) for i in range(3)], 1)
    return pos, W


def vertex_normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.nan_to_num(n)
    out = np.stack([np.bincount(f.ravel(), np.repeat(n[:, k], 3), len(v)) for k in range(3)], 1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def ambient_occlusion(v, f, n_dirs=96, size=700, normals=None):
    """Share of the sky each vertex can see (0 = deep sulcus, 1 = open)."""
    n = vertex_normals(v, f) if normals is None else normals
    k = np.arange(n_dirs) + .5
    ph = np.arccos(1 - 2 * k / n_dirs); th = np.pi * (1 + 5 ** .5) * k
    D = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1)
    c = (np.nanmin(v, 0) + np.nanmax(v, 0)) / 2
    r = np.nanmax(np.linalg.norm(v - c, axis=1)); s = size / (2.04 * r)
    num = np.zeros(len(v)); den = np.zeros(len(v))
    for d in D:
        up = np.array([0, 0, 1.0]) if abs(d[2]) < .9 else np.array([0, 1.0, 0])
        a = np.cross(up, d); a /= np.linalg.norm(a); M = np.stack([a, np.cross(d, a), d])
        P = (v - c) @ M.T
        g = rasterize(P, f, size, size, s, (0, 0))
        xi = np.clip(np.rint(P[:, 0] * s + size / 2 - .5), 0, size - 1).astype(int)
        yi = np.clip(np.rint(size / 2 - .5 - P[:, 1] * s), 0, size - 1).astype(int)
        cos = np.clip(n @ d, 0, None)
        num += cos * (P[:, 2] >= g.depth[yi, xi] - 2.2 / s - .4)
        den += cos
    return num / np.maximum(den, 1e-9)
