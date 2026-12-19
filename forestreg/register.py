"""Automatic registration CLI. Neither imports evaluation nor takes a truth path."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import canopy
from .cloud import DATA, ROOT, pairs, read, centroids
from .geometry import apply, coarse, normals, subset, dot

RUNS = ROOT / "runs"
LEVELS = ((.8, 1.6, 24), (.4, .8, 20), (.2, .4, 16))


def refine(x, y, initial, distance, iterations):
    T = initial.copy()
    tree = cKDTree(y)
    n = normals(y, tree, distance * 1.5)
    for it in range(iterations):
        p = apply(x, T)
        d, j = tree.query(p, distance_upper_bound=distance, workers=3)
        mask = np.isfinite(d)
        a, b, normal = p[mask], y[j[mask]], n[j[mask]]
        residual = dot(a - b, normal)
        design = np.column_stack((np.cross(a, normal), normal))
        # Huber IRLS. The point-to-plane derivative is [p cross n, n].
        w = np.sqrt(np.minimum(1., .2 * distance / np.maximum(abs(residual), 1e-10)))
        step, _, rank, _ = np.linalg.lstsq(design*w[:, None], -residual*w, rcond=None)
        if rank < 6:
            return T, dict(iterations=it, status="degenerate")
        delta = np.eye(4)
        delta[:3, :3] = Rotation.from_rotvec(step[:3]).as_matrix()
        delta[:3, 3] = step[3:]
        T = delta @ T
        if np.linalg.norm(step[:3]) < 1e-5 and np.linalg.norm(step[3:]) < 1e-4:
            return T, dict(iterations=it+1, status="converged")
    return T, dict(iterations=iterations, status="limit")


def measure(p, tree, T, threshold=.4):
    d = tree.query(apply(p, T), workers=3)[0]
    good = d <= threshold
    return dict(coverage=float(good.mean()),
                rmse=float(np.sqrt(np.mean(d[good]**2))) if good.any() else None)


def align(src, dst, method="canopy"):
    rng = np.random.default_rng(42)
    if method == "canopy":
        T, info = canopy.coarse(src, dst)
    elif method == "fpfh":
        T, info = coarse(src, dst, rng)
    else:
        raise ValueError("Unknown registration method")
    results = dict(raw=np.eye(4), coarse=T)
    trace = []
    for size, limit, iters in LEVELS:
        x = subset(centroids([src], size) if size > .2 else src, 45000, rng)
        y = centroids([dst], size) if size > .2 else dst
        T, stats = refine(x, y, T, limit, iters)
        trace.append(dict(voxel=size, distance=limit, **stats))
    results["final"] = T
    tree, sample = cKDTree(dst), subset(src, 60000, rng)
    quality = {key: measure(sample, tree, mat) for key, mat in results.items()}
    return dict(seed=42, **info, trace=trace, quality=quality,
                matrices={k: t.tolist() for k, t in results.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python main.py register")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=RUNS)
    parser.add_argument("--plots", nargs="+")
    parser.add_argument("--method", choices=["canopy", "fpfh"], default="canopy")
    args = parser.parse_args(argv)
    inputs = pairs(args.data)
    if not inputs:
        parser.error("No complete LAS pairs found")
    args.out.mkdir(parents=True, exist_ok=True)
    for prior in args.out.glob("S??.json"):
        if json.loads(prior.read_text(encoding="utf8")).get("method", "fpfh") != args.method:
            parser.error("Output folder contains a different method. Choose another --out.")
    for plot in args.plots or inputs:
        if plot not in inputs:
            parser.error(f"Missing pair {plot}")
        t = time.perf_counter()
        files = inputs[plot]
        print("Processing", plot, flush=True)
        x, y = (read(f) for f in files)
        report = align(x, y, args.method)
        report.update(id=plot, method=args.method, seconds=round(time.perf_counter()-t, 2),
                      voxels=[len(x), len(y)], difficulty=files[0].parents[1].name.split("Difficulty")[0])
        tmp = args.out / f"{plot}.partial"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        tmp.replace(args.out / f"{plot}.json")
        print(plot, report["init"], report["seconds"], report["quality"], flush=True)
        del x, y


if __name__ == "__main__":
    main()
