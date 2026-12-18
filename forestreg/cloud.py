"""Read complete LAS pairs only. No evaluation files enter this module."""
from pathlib import Path
import argparse
import os

import laspy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "ForestReg"
CACHE = ROOT / "cache"
FINE = 0.2


def inspect(path):
    with laspy.open(path) as f:
        h = f.header
        expected = h.offset_to_point_data + h.point_count * h.point_format.size
        if not h.point_count or path.stat().st_size < expected:
            raise ValueError(f"Empty or truncated LAS: {path}")
        return h


def pairs(data=DATA):
    # Downloader renames .partial to .las only after SHA-256 verification.
    out = {}
    for tls in sorted(data.glob("*Difficulty/S[0-9][0-9]/TLS_norm.las")):
        uls = tls.with_name("ULS_norm.las")
        if not uls.is_file():
            continue
        key = tls.parent.name
        if key in out:
            raise ValueError(f"Duplicate plot {key}")
        for path in (tls, uls):
            inspect(path)
        out[key] = (tls, uls)
    return dict(sorted(out.items()))


def keys(xyz, size):
    if not np.isfinite(xyz).all() or not np.isfinite(size) or size <= 0:
        raise ValueError("Invalid coordinates or voxel size")
    i = np.floor(xyz / size) + 2**20
    if i.min() < 0 or i.max() >= 2**21:
        raise ValueError("Coordinates exceed local grid extent")
    x, y, z = i.astype(np.int64).T
    return (x << 42) | (y << 21) | z


def reduce_cells(k, values):
    # The fourth column counts original points, not chunk centroids.
    key, group = np.unique(k, return_inverse=True)
    sums = np.column_stack([np.bincount(group.ravel(), weights=v) for v in values.T])
    return key, sums


def centroids(blocks, size):
    # Binary merging limits the number of partial tables kept in memory.
    levels = {}
    for xyz in blocks:
        if not len(xyz):
            continue
        k, v = reduce_cells(keys(xyz, size), np.column_stack((xyz, np.ones(len(xyz)))))
        level = 0
        while level in levels:
            old_k, old_v = levels.pop(level)
            k, v = reduce_cells(np.concatenate((old_k, k)), np.vstack((old_v, v)))
            level += 1
        levels[level] = k, v
    if not levels:
        raise ValueError("No points")
    k, v = zip(*levels.values())
    _, a = reduce_cells(np.concatenate(k), np.vstack(v))
    return a[:, :3] / a[:, 3:]


def read(path, size=FINE, chunk=500_000, cache=CACHE):
    import hashlib
    h = inspect(path)
    sig = f"v1|{path.resolve()}|{path.stat().st_size}|{path.stat().st_mtime_ns}|{size}"
    name = hashlib.sha256(sig.encode()).hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{path.parent.name}_{path.stem}_{name}.npy"
    if not target.exists():
        with laspy.open(path) as f:
            points = centroids((np.column_stack((b.x, b.y, b.z)) for b in f.chunk_iterator(chunk)), size)
            if f.points_read != h.point_count:
                raise IOError(f"Incomplete read of {path}")
        tmp = target.with_suffix(f".{os.getpid()}.npy")
        np.save(tmp, points)
        tmp.replace(target)
    return np.load(target, allow_pickle=False)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python main.py cloud")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--prepare", nargs="*", help="Cache all complete pairs or selected IDs")
    args = parser.parse_args(argv)
    available = pairs(args.data)
    if not available:
        parser.error(f"No complete TLS/ULS pairs found in {args.data}")
    print(f"{len(available)}/17 complete plots:", ", ".join(available))
    for plot in (args.prepare or available):
        if plot not in available:
            parser.error(f"Missing pair {plot} in {args.data}")
        for file in available[plot]:
            h = inspect(file)
            print(plot, file.stem, h.point_count, h.mins.round(2), h.maxs.round(2), flush=True)
            if args.prepare is not None:
                print("  voxels", len(read(file)), flush=True)


if __name__ == "__main__":
    main()
