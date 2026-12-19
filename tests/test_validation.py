import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from forestreg.evaluate import metric
from forestreg.export import export, validate, IDS, COLUMNS


class Validation(unittest.TestCase):
    def test_score(self):
        t = np.eye(4)
        t[:3, :3] = Rotation.from_euler("z", 3, degrees=True).as_matrix()
        t[0, 3] = .8
        score = metric(t, np.eye(4))
        self.assertAlmostEqual(score["NTE"], 1.)
        self.assertEqual(score["success"], 1)
        t[0, 3] = 1.01
        self.assertEqual(metric(t, np.eye(4))["success"], 0)

    def test_invalid(self):
        for value in (-1, 0, np.nan):
            with self.assertRaises(ValueError):
                validate(np.diag([value, 1, 1, 1]))

    def test_complete_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            out = folder / "submission.csv"
            for i in IDS:
                row = dict(id=i, matrices=dict(final=np.eye(4).tolist()))
                (folder / f"{i}.json").write_text(json.dumps(row))
                if i == "S01":
                    with self.assertRaises(ValueError):
                        export(folder, out)
                    self.assertFalse(out.exists())
            export(folder, out)
            with out.open() as fp:
                rows = list(csv.reader(fp))
            self.assertEqual(rows[0], ["id"] + COLUMNS)
            self.assertEqual([r[0] for r in rows[1:]], IDS)
            self.assertEqual(len(rows[-1]), 17)
            row["method"] = "canopy"
            (folder / "S17.json").write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Mixed registration methods"):
                export(folder, out)
