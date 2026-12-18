"""Rigid transforms and feature-based global alignment. Coordinates in metres."""
import numpy as np
from scipy.spatial import cKDTree

from .cloud import centroids


def apply(p, T):
    return p @ T[:3, :3].T + T[:3, 3]


def rigid(a, b):
    """Batched Kabsch, (..., n, 3), with reflection correction."""
    ac, bc = a.mean(-2), b.mean(-2)
    h = (a - ac[..., None, :]).swapaxes(-1, -2) @ (b - bc[..., None, :])
    u, _, vt = np.linalg.svd(h)
    u[..., :, -1] *= np.sign(np.linalg.det(u @ vt))[..., None]
    R = (u @ vt).swapaxes(-1, -2)
    T = np.broadcast_to(np.eye(4), (*R.shape[:-2], 4, 4)).copy()
    T[..., :3, :3] = R
    T[..., :3, 3] = bc - (R @ ac[..., None])[..., 0]
    return T


def subset(p, n, rng):
    return p[rng.choice(len(p), n, replace=False)] if len(p) > n else p


def normals(p, tree, radius, k=24):
    result = np.empty_like(p, dtype=float)
    for i in range(0, len(p), 8192):
        x = p[i:i+8192]
        dist, idx = tree.query(x, k=k, distance_upper_bound=radius)
        valid = np.isfinite(dist)
        y = p[np.where(valid, idx, 0)]
        mean = (y * valid[..., None]).sum(1) / valid.sum(1)[:, None]
        y = (y - mean[:, None]) * valid[..., None]
        eig, vec = np.linalg.eigh(y.transpose(0, 2, 1) @ y)
        n = vec[:, :, 0]
        n[n[:, 2] < 0] *= -1
        n[eig[:, 1] < 1e-10] = 0
        result[i:i+len(x)] = n
    return result


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def fpfh(p, voxel):
    """33-bin FPFH with canonical pair order and inverse distance weighting."""
    tree = cKDTree(p)
    n = normals(p, tree, 2.5 * voxel)
    d, idx = tree.query(p, k=49, distance_upper_bound=5 * voxel)
    d, idx = d[:, 1:], idx[:, 1:]
    valid = np.isfinite(d) & (d > 1e-10)
    idx[~valid] = 0
    valid &= (dot(n, n)[:, None] > .5) & (dot(n[idx], n[idx]) > .5)
    spfh = np.zeros((len(p), 33))
    for i in range(0, len(p), 2048):
        a, b = np.nonzero(valid[i:i+2048])
        a += i
        j = idx[a, b]
        direction = (p[j] - p[a]) / d[a, b, None]
        flip = np.abs(dot(n[a], direction)) < np.abs(dot(n[j], direction))
        direction[flip] *= -1
        u, other = n[np.where(flip, j, a)], n[np.where(flip, a, j)]
        v = np.cross(direction, u)
        v /= np.maximum(1e-12, np.linalg.norm(v, axis=1))[:, None]
        theta = np.arctan2(dot(np.cross(u, v), other), dot(u, other)) / np.pi
        for offset, channel in enumerate((dot(v, other), dot(u, direction), theta)):
            bins = np.clip(((channel + 1) * 5.5).astype(int), 0, 10)
            np.add.at(spfh, (a, offset * 11 + bins), 1)
    spfh /= valid.sum(1).clip(1)[:, None]
    weights = valid / np.maximum(d, 1e-10)
    weights /= weights.sum(1, keepdims=True).clip(1e-10)
    out = spfh.copy()
    for i in range(0, len(p), 2048):
        s = slice(i, i + 2048)
        out[s] += np.einsum("ij,ijk->ik", weights[s], spfh[idx[s]])
    keep = valid.sum(1) >= 6
    return p[keep], out[keep]


def correspondences(x, y, voxel):
    from scipy.spatial.distance import cdist
    a, f = fpfh(x, voxel)
    b, g = fpfh(y, voxel)
    if min(len(f), len(g)) < 3:
        raise ValueError("Insufficient local structure for FPFH")
    # Block distance matrix avoids a quadratic memory allocation.
    ab = np.empty(len(a), int)
    best, ba = np.full(len(b), np.inf), np.zeros(len(b), int)
    for i in range(0, len(a), 256):
        ds = cdist(f[i:i+256], g, "sqeuclidean")
        ab[i:i+len(ds)] = ds.argmin(1)
        j = ds.argmin(0)
        v = ds[j, np.arange(len(b))]
        use = v < best
        best[use], ba[use] = v[use], i + j[use]
    mutual = ba[ab] == np.arange(len(a))
    return a[mutual], b[ab[mutual]]


def proposals(a, b, rng, trials=60000):
    """Three-point RANSAC. Score survivors by consistency with feature matches."""
    if len(a) < 3:
        return []
    ids = rng.integers(len(a), size=(trials, 3))
    x, y = a[ids], b[ids]
    def edges(z):
        return np.linalg.norm(z - z[:, [1, 2, 0]], axis=2)
    ex, ey = edges(x), edges(y)
    ok = (ex.min(1) > 1.) & (np.minimum(ex, ey) >= .88 * np.maximum(ex, ey)).all(1)
    ok &= np.linalg.norm(np.cross(x[:, 1]-x[:, 0], x[:, 2]-x[:, 0]), axis=1) > 1
    candidates = rigid(x[ok], y[ok])
    # Also consider upright two-match models when roll and pitch are small.
    xy = (x[:, 1] - x[:, 0])[:, :2]
    uv = (y[:, 1] - y[:, 0])[:, :2]
    keep = (ex[:, 0] > 2) & (np.abs(ex[:, 0] - ey[:, 0]) < .75)
    keep &= np.abs((x[:, 1, 2]-x[:, 0, 2]) - (y[:, 1, 2]-y[:, 0, 2])) < .75
    xy, uv = xy[keep], uv[keep]
    ang = np.arctan2(uv[:, 1], uv[:, 0]) - np.arctan2(xy[:, 1], xy[:, 0])
    c, s = np.cos(ang), np.sin(ang)
    upright = np.tile(np.eye(4), (len(ang), 1, 1))
    upright[:, :2, :2] = np.stack((c, -s, s, c), axis=1).reshape(-1, 2, 2)
    upright[:, :3, 3] = y[keep, 0] - (upright[:, :3, :3] @ x[keep, 0, :, None])[:, :, 0]
    ranked = []
    for group in (candidates, upright):
        if not len(group):
            continue
        counts = []
        for i in range(0, len(group), 64):
            t = group[i:i+64]
            err = a @ t[:, :3, :3].transpose(0, 2, 1) + t[:, None, :3, 3] - b
            counts.extend((dot(err, err) < 1.2**2).sum(1))
        ranked.extend(group[np.argsort(counts)[-12:]])
    return ranked


def coarse(source, target, rng):
    clouds = [centroids([p], .8) for p in (source, target)]
    x, y = [subset(p, 12000, rng) for p in clouds]
    a, b = correspondences(x, y, .8)
    models = proposals(a, b, rng)
    feature_count = len(models)
    # Centred LAS files provide two weak, explicitly labelled control hypotheses.
    prior = np.eye(4)
    prior[2, 3] = np.quantile(target[:, 2], .02) - np.quantile(source[:, 2], .02)
    models.extend([np.eye(4), prior])
    trees = [cKDTree(p) for p in clouds]
    u, v = [subset(p, 3500, rng) for p in clouds]
    def cost(T):
        d1 = trees[1].query(apply(u, T), distance_upper_bound=2)[0]
        d2 = trees[0].query(apply(v, np.linalg.inv(T)), distance_upper_bound=2)[0]
        return np.minimum(d1, 2).mean() + np.minimum(d2, 2).mean()
    scores = [float(cost(T)) for T in models]
    best = int(np.argmin(scores))
    labels = ["FPFH-RANSAC"] * feature_count + ["identity", "height"]
    return models[best], dict(matches=len(a), hypotheses=feature_count, init=labels[best],
                              coarse_cost=scores[best])
