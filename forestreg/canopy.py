"""Gravity-aligned TLS -> ULS initialization from above-ground vegetation.

Coordinates are metres. The two XY grids retain their own origins. No plot
identifier, difficulty label, reference matrix or manual landmark is used.
"""
from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import (distance_transform_edt, gaussian_filter,
                           grey_opening, map_coordinates)


@dataclass
class Grid:
    start: np.ndarray
    signal: np.ndarray
    terrain: np.ndarray
    observed: np.ndarray


def project(points, cell=.5):
    """Suppress terrain, dense patches and artificial survey boundaries."""
    xy = np.rint(points[:, :2] / cell).astype(np.int64)
    start = xy.min(axis=0) - 2
    shape = xy.max(axis=0) - start + 3
    if int(shape[0]) * int(shape[1]) > 8_000_000:
        raise ValueError("XY extent exceeds the plot grid budget")
    i, j = (xy - start).T
    low = np.full(shape, np.inf)
    np.minimum.at(low, (i, j), points[:, 2])
    valid = np.isfinite(low)
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    terrain = gaussian_filter(grey_opening(low[tuple(nearest)], size=9), 1.5)

    high = points[:, 2] - terrain[i, j] > 1.2
    bins = (i * shape[1] + j)[high]
    density = np.log1p(np.bincount(bins, minlength=low.size).reshape(low.shape))
    support = gaussian_filter(valid.astype(float), 2) > .35
    weight = gaussian_filter(support.astype(float), 4.5)
    background = gaussian_filter(density * support, 4.5) / np.maximum(weight, 1e-8)
    signal = gaussian_filter((density - background) * support, .85)
    norm = np.linalg.norm(signal)
    if norm < 1e-8:
        raise ValueError("No usable vegetation contrast for canopy matching")
    return Grid(start, signal / norm, terrain, valid)


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def samples(grid):
    pixels = np.argwhere(np.abs(grid.signal) > 1e-7)
    anchor = grid.start + np.array(grid.signal.shape) // 2
    return pixels + grid.start - anchor, grid.signal[tuple(pixels.T)], anchor


def correlate(source, target):
    """Linear cross-correlation over all shifts, with a coarse-to-fine yaw sweep."""
    x, a, origin_x = samples(source)
    y, b, origin_y = samples(target)
    # Cover every relative displacement, even after rotating the source.
    radius = np.ceil(np.linalg.norm(x, axis=1).max()) + np.abs(y).max() + 2
    n = next_fast_len(int(2 * radius + 1), real=True)
    if n > 4096:
        raise ValueError("Correlation grid too large for a single plot")
    image = np.zeros((n, n), np.float32)
    image[tuple(y.T)] = b
    spectrum = rfft2(image)

    def trial(degrees):
        R = rotation(np.deg2rad(degrees))
        uv = x @ R.T
        i, j = np.floor(uv).astype(np.int64).T
        du, dv = uv[:, 0] - i, uv[:, 1] - j
        image.fill(0)
        # Bilinear splatting. Wrap each axis separately at the FFT origin.
        for di, wx in ((0, 1-du), (1, du)):
            for dj, wy in ((0, 1-dv), (1, dv)):
                keys = ((i + di) % n) * n + (j + dj) % n
                image.ravel()[:] += np.bincount(keys, weights=a*wx*wy, minlength=n*n)
        corr = irfft2(spectrum * rfft2(image).conj(), s=image.shape)
        idx = np.unravel_index(corr.argmax(), corr.shape)
        lag = (np.array(idx) + n//2) % n - n//2
        shift = origin_y + lag - R @ origin_x
        score = float(corr[idx] / max(np.sqrt(np.sum(image**2)), 1e-10))
        return score, degrees, R, shift

    best = None
    for angles in (np.arange(-180, 180, 2), np.arange(-5, 6)*.25, np.arange(-5, 6)*.05):
        center = 0 if best is None else best[1]
        best = max((trial(center + a) for a in angles), key=lambda item: item[0])
    return best


def coarse(src, dst, cell=.5):
    """Estimate yaw and XY by correlation, then Z from overlapping ground cells."""
    a, b = project(src, cell), project(dst, cell)
    score, yaw, R, shift = correlate(a, b)
    uv = np.argwhere(a.observed)
    xy = (uv + a.start) @ R.T + shift - b.start
    heights = map_coordinates(b.terrain, xy.T, order=1, cval=np.nan)
    support = map_coordinates(b.observed.astype(float), xy.T, order=1, cval=0)
    dz = heights - a.terrain[tuple(uv.T)]
    valid = np.isfinite(dz) & (support > .4)
    if valid.sum() < 12:
        raise ValueError("Too few overlapping ground cells")
    T = np.eye(4)
    T[:2, :2] = R
    T[:2, 3] = shift * cell
    T[2, 3] = np.median(dz[valid])
    return T, dict(init="canopy-FFT", correlation=score, yaw_deg=float(yaw),
                   ground_pairs=int(valid.sum()), grid_m=cell)
