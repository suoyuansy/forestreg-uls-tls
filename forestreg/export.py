"""Validate and export saved predictions without accessing a truth file."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

IDS = [f"S{i:02d}" for i in range(1, 18)]
COLUMNS = [f"m{i}{j}" for i in range(4) for j in range(4)]


def validate(matrix):
    T = np.array(matrix, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError("Expected finite 4x4 matrix")
    R = T[:3, :3]
    if not (np.allclose(T[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            and np.linalg.norm(R.T @ R - np.eye(3)) < 1e-6
            and np.linalg.det(R) > 0):
        raise ValueError("Invalid rigid transform")
    return T


def predictions(folder):
    rows = {}
    for f in sorted(folder.glob("S*.json")):
        row = json.loads(f.read_text(encoding="utf8"))
        if row["id"] != f.stem or f.stem not in IDS:
            raise ValueError(f"Invalid plot ID in {f}")
        rows[f.stem] = row
    if not rows:
        raise ValueError("No saved predictions")
    if len({row.get("method", "fpfh") for row in rows.values()}) != 1:
        raise ValueError("Mixed registration methods. Use one runs folder per method.")
    return rows


def export(folder, target):
    rows = predictions(folder)
    missing = sorted(set(IDS) - rows.keys())
    if missing:
        raise ValueError(f"Missing plots: {missing}")
    records = [[i, *validate(rows[i]["matrices"]["final"]).ravel()] for i in IDS]
    with target.open("w", encoding="utf8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["id", *COLUMNS])
        writer.writerows(records)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python main.py export")
    parser.add_argument("--runs", type=Path, default=Path(__file__).resolve().parents[1] / "runs")
    args = parser.parse_args(argv)
    export(args.runs, args.runs / "submission.csv")


if __name__ == "__main__":
    main()
