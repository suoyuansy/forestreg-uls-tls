"""Post-hoc evaluation. This program cannot update any predicted matrix."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .export import IDS, COLUMNS, predictions, validate

WEIGHTS = {"Low": 1., "Medium": 1.5, "High": 2.}


def rotation(A):
    u, _, vt = np.linalg.svd(A)
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    return u @ vt


def metric(T, gt):
    T = validate(T)
    if gt.shape != (4, 4) or not np.isfinite(gt).all():
        raise ValueError("Invalid reference matrix")
    d = rotation(T[:3, :3]) @ rotation(gt[:3, :3]).T
    re = np.rad2deg(np.arccos(np.clip((np.trace(d)-1)/2, -1, 1)))
    if np.allclose(T[:3, :3], gt[:3, :3], atol=1e-12, rtol=1e-12):
        re = 0.
    te = np.linalg.norm(T[:3, 3]-gt[:3, 3])
    return dict(RE_deg=float(re), TE_m=float(te), NTE=float(np.hypot(re/5, te)),
                success=int(re <= 5 and te <= 1))


def evaluate(folder, truth):
    rows = predictions(folder)
    with truth.open(encoding="utf-8-sig", newline="") as fp:
        data = list(csv.DictReader(fp))
    gt = {r["id"]: r for r in data}
    if len(data) != 17 or set(gt) != set(IDS):
        raise ValueError("Expected exactly one reference row for each of S01..S17")
    records = []
    for stage in ("raw", "coarse", "final"):
        group = []
        for plot, row in rows.items():
            ref = gt[plot]
            level = ref["difficulty"].strip().title()
            if row["difficulty"] != level:
                raise ValueError(f"Difficulty mismatch: {plot}")
            T = np.array([float(ref[k]) for k in COLUMNS]).reshape(4, 4)
            score = metric(row["matrices"][stage], T)
            group.append(dict(id=plot, stage=stage, difficulty=level, weight=WEIGHTS[level],
                              **score))
        records.extend(group)
        weights = [g["weight"] for g in group]
        avg = lambda key: np.average([g[key] for g in group], weights=weights)
        print(f"{stage:7} {len(group)}/17  mNTE={np.mean([g['NTE'] for g in group]):.5f}  "
              f"wNTE={avg('NTE'):.5f}  wSuccess={avg('success'):.2%}  "
              f"wRE={avg('RE_deg'):.4f}  wTE={avg('TE_m'):.4f}")
    with (folder / "evaluation.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python main.py evaluate")
    parser.add_argument("--runs", type=Path, default=Path(__file__).resolve().parents[1] / "runs")
    parser.add_argument("--truth", type=Path, required=True)
    args = parser.parse_args(argv)
    evaluate(args.runs, args.truth)


if __name__ == "__main__":
    main()
