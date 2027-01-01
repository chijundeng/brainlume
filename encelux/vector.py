"""Label image -> clean, gap-free vector regions with shared borders."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def despeckle(L, min_px):
    """Merge fragments smaller than ``min_px`` pixels into their surroundings."""
    if min_px <= 1: return L
    lo = int(L.min()); objs = ndi.find_objects(L - lo + 1); bad = np.zeros(L.shape, bool)
    for k, sl in enumerate(objs):
        if sl is None: continue
        u = k + lo; m = L[sl] == u; c, n = ndi.label(m)
        if n == 1 and u != -1: continue
        s = np.bincount(c.ravel()); small = np.flatnonzero(s < min_px); small = small[small > 0]
        if len(small) == n and u > 0: small = small[small != 1 + np.argmax(s[1:])]        # a visible region never vanishes
        if len(small): hit = np.zeros(n + 1, bool); hit[small] = True; bad[sl] |= hit[c]
    if not bad.any(): return L
    out = L.copy(); c, n = ndi.label(bad, np.ones((3, 3)))
    for sl in ndi.find_objects(c):         # the nearest other pixel always touches the fragment, so its own box is enough
        sl = tuple(slice(max(q.start - 1, 0), q.stop + 1) for q in sl); b = bad[sl]; i = ndi.distance_transform_edt(b, return_distances=False, return_indices=True); out[sl][b] = L[sl][tuple(i[:, b])]
    return out


def trace(L):
    """Split all borders of a label image into arcs between junctions.

    Returns [(points (n, 2) as x, y in pixel-corner units, label_left, label_right)].
    """
    P = np.pad(L, 1, constant_values=-1); H, W = P.shape; nW = W + 1
    # directed unit steps along pixel corners; "left" is the label on the left when walking with y down
    r, c = np.nonzero(P[:, 1:] != P[:, :-1])        # vertical crack at x=c+1 from y=r to r+1 (walking down: left = right pixel)
    va, vb, vl, vr = r * nW + c + 1, (r + 1) * nW + c + 1, P[r, c + 1], P[r, c]
    r, c = np.nonzero(P[1:] != P[:-1])              # horizontal crack at y=r+1 from x=c to c+1 (walking right: left = upper pixel)
    ha, hb, hl, hr = (r + 1) * nW + c, (r + 1) * nW + c + 1, P[r, c], P[r + 1, c]
    a = np.r_[va, ha]; b = np.r_[vb, hb]; l = np.r_[vl, hl]; rr = np.r_[vr, hr]; n = len(a)
    if not n: return []
    # half edges: e and e+n reversed
    A = np.r_[a, b]; B = np.r_[b, a]; Lf = np.r_[l, rr]; Rt = np.r_[rr, l]
    deg = np.bincount(A, minlength=(H + 1) * nW); order = np.argsort(A, kind='stable'); start = np.searchsorted(A[order], np.arange((H + 1) * nW + 1))
    used = np.zeros(2 * n, bool); arcs = []
    A_, B_, order_, start_, deg_ = A.tolist(), B.tolist(), order.tolist(), start.tolist(), deg.tolist()

    def walk(e):
        pts = [A_[e]]; first = e
        while True:
            used[e] = True; used[(e + n) % (2 * n)] = True; q = B_[e]; pts.append(q)
            if deg_[q] != 2: return pts
            nxt = [x for x in order_[start_[q]:start_[q + 1]] if x != (e + n) % (2 * n)][0]
            if nxt == first or used[nxt]: return pts
            e = nxt
    for v in np.flatnonzero((deg != 2) & (deg > 0)).tolist():
        for e in order_[start_[v]:start_[v + 1]]:
            if not used[e]: arcs.append((walk(e), Lf[e], Rt[e]))
    for e in range(n):
        if not used[e]: arcs.append((walk(e), Lf[e], Rt[e]))
    return [(np.c_[np.array(p) % nW - 1., np.array(p) // nW - 1.], int(x), int(y)) for p, x, y in arcs]


def smooth_arc(p, sigma):
    """Gaussian smoothing along an arc; open ends (junctions) stay put."""
    if len(p) < 4 or sigma <= 0: return p
    if np.array_equal(p[0], p[-1]):
        s = min(sigma, len(p) / 8); q = ndi.gaussian_filter1d(p[:-1], s, axis=0, mode='wrap'); return np.r_[q, q[:1]]
    s = min(sigma, len(p) / 5); ext = 2 * p[[0]] - p[1:][::-1], p, 2 * p[[-1]] - p[:-1][::-1]
    q = ndi.gaussian_filter1d(np.concatenate(ext), s, axis=0)[len(p) - 1:2 * len(p) - 1]; q[0], q[-1] = p[0], p[-1]
    return q


def simplify(p, eps):
    """Douglas-Peucker."""
    n = len(p)
    if n < 4: return p
    keep = np.zeros(n, bool); closed = np.allclose(p[0], p[-1])
    if closed:
        m = int(np.argmax(((p - p[0]) ** 2).sum(1))); st = [(0, m), (m, n - 1)]; keep[[0, m, n - 1]] = True
    else: st = [(0, n - 1)]; keep[[0, n - 1]] = True
    while st:
        i, j = st.pop()
        if j <= i + 1: continue
        d = p[j] - p[i]; q = p[i + 1:j] - p[i]; L = np.hypot(*d)
        e = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / L if L > 0 else np.hypot(*q.T)
        k = int(e.argmax())
        if e[k] > eps: k += i + 1; keep[k] = True; st += [(i, k), (k, j)]
    return p[keep]


def bezier(p):
    """Catmull-Rom spline through the points as cubic Bezier control points (3 per segment)."""
    if len(p) < 3: return np.stack([p[:-1] + (p[1:] - p[:-1]) / 3, p[:-1] + 2 * (p[1:] - p[:-1]) / 3, p[1:]], 1).reshape(-1, 2)
    closed = np.allclose(p[0], p[-1]); a = np.r_[p[[-2]] if closed else p[[0]], p, p[[1]] if closed else p[[-1]]]
    t = (a[2:] - a[:-2]) / 6; s = np.hypot(*(p[1:] - p[:-1]).T)[:, None]
    t0, t1 = t[:-1], t[1:]
    lim = lambda t: t * np.minimum(1, .4 * s / np.maximum(np.hypot(*t.T)[:, None], 1e-9))       # no overshoot on uneven spacing
    return np.stack([p[:-1] + lim(t0), p[1:] - lim(t1), p[1:]], 1).reshape(-1, 2)


class RegionPaths:
    """Vector geometry of one view: arcs shared between neighbours, so no gaps or overlaps."""

    def __init__(self, L, sigma=2.2, eps=.18, min_px=12):
        self.L = despeckle(L, min_px)
        self.arcs = []
        for p, a, b in trace(self.L):
            q = simplify(smooth_arc(p, sigma), eps)
            self.arcs.append((q[0], bezier(q), a, b))

    def labels(self): return [int(u) for u in np.unique(self.L) if u >= 0]

    def _rev(self, start, bz):
        q = np.r_[start[None], bz]; q = q[::-1]; return q[0], q[1:]

    def loops(self, u):
        """Closed loops around label ``u`` as (start, bezier points)."""
        seg = [self._rev(s, b) if r == u else (s, b) for s, b, l, r in self.arcs if (l == u) != (r == u)]
        key = lambda q: (round(float(q[0]), 3), round(float(q[1]), 3)); by = {}
        for i, (s, b) in enumerate(seg): by.setdefault(key(s), []).append(i)
        left = set(range(len(seg))); out = []
        while left:
            i = min(left); left.discard(i); by[key(seg[i][0])].remove(i); s0 = seg[i][0]; pts = [seg[i][1]]; end = pts[-1][-1]
            while key(end) != key(s0):
                c = by.get(key(end), [])
                if not c: break
                j = c.pop(); left.discard(j); pts.append(seg[j][1]); end = pts[-1][-1]
            out.append((s0, np.concatenate(pts)))
        return out

    def path(self, u, tf=lambda x: x):
        return _mpl(self.loops(u), tf)

    def outline(self, tf=lambda x: x):
        return _mpl([(s, b) for s, b, l, r in self.arcs if (l == -1) != (r == -1)], tf, close=False)

    def borders(self, tf=lambda x: x, wall=True):
        return _mpl([(s, b) for s, b, l, r in self.arcs if l != -1 and r != -1 and (wall or (l > 0 and r > 0))], tf, close=False)


def _mpl(loops, tf, close=True):
    from matplotlib.path import Path
    V, C = [], []
    for s, b in loops:
        V += [tf(s[None]), tf(b)]; C += [Path.MOVETO] + [Path.CURVE4] * len(b)
        if close: V.append(tf(s[None])); C.append(Path.CLOSEPOLY)
    return Path(np.concatenate(V), C) if V else None


def filled_shapes(Z, level, sigma=0, tf=lambda x: x, min_area=20, eps=.25):
    """Smooth filled outlines of Z > level (used for sulcal shading and ink lines)."""
    from contourpy import FillType, contour_generator
    Z = np.pad(ndi.gaussian_filter(Z, sigma) if sigma else Z, 1, constant_values=min(float(np.min(Z)), level) - 1e-3)
    pts, off = contour_generator(z=Z, fill_type=FillType.OuterOffset).filled(level, float(np.max(Z)) + 1)
    loops = []
    for p, o in zip(pts, off):
        for i, (a, b) in enumerate(zip(o[:-1], o[1:])):
            q = p[a:b] - .5                 # pixel centres -> corner units (after padding by one)
            x, y = q[:-1].T; A = abs((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) / 2
            if A < min_area:
                if i == 0: break
                continue
            q = simplify(q, eps); loops.append((q[0], bezier(q)))
    return _mpl(loops, tf)
