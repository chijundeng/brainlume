"""Label volume -> smooth, volume-preserving surface mesh."""
import numpy as np
from scipy import ndimage as ndi


def label_volume_to_mesh(mask, affine, sigma=.8, taubin=20):
    """Mesh one binary structure in the coordinates given by ``affine``.

    The mask is blurred slightly to remove voxel steps and the iso-level is then
    chosen so that the enclosed volume equals the voxel volume of the mask, so
    small nuclei neither shrink nor disappear.
    """
    try:
        from skimage.measure import marching_cubes
    except ImportError as e:
        raise ImportError('Meshing a volume needs scikit-image: pip install "encelux[volume]"') from e
    mask = np.asarray(mask, bool)
    if not mask.any():
        raise ValueError('empty structure')
    ij = np.argwhere(mask); pad = 5
    lo = ij.min(0) - pad; hi = ij.max(0) + pad + 1
    box = np.zeros(hi - lo, np.float32)
    box[tuple((ij - lo).T)] = 1
    vox = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
    z = max(1, int(np.ceil(vox.max() / (.55 if len(ij) < 1500 else 1.05))))
    if z > 1:
        box = np.repeat(np.repeat(np.repeat(box, z, 0), z, 1), z, 2)
    g = ndi.gaussian_filter(box, sigma * vox.max() / vox * z) if sigma else box
    n = int(box.sum())
    level = float(np.partition(g.ravel(), -n)[-n]) if sigma else .5
    v, f, *_ = marching_cubes(g, min(max(level, 1e-3), .95))
    v = (v + .5) / z - .5 + lo
    v = v @ np.asarray(affine)[:3, :3].T + np.asarray(affine)[:3, 3]
    v = smooth_mesh(v, f, taubin)
    vol = np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum()
    return v, (f if vol > 0 else f[:, ::-1])


def smooth_mesh(v, f, n=10, lam=.5, mu=-.53):
    """Taubin smoothing (does not shrink the mesh)."""
    from scipy import sparse
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]])
    A = sparse.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),) * 2); A.data[:] = 1
    D = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)); L = D @ A
    for _ in range(n):
        for k in (lam, mu): v = v + k * (L @ v - v)
    return v
