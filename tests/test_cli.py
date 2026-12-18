"""The root entry point must work outside the repository and without truth."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import laspy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class EntryPoint(unittest.TestCase):
    def test_read_from_other_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "LowDifficulty" / "S14"
            p.mkdir(parents=True)
            las = laspy.create(point_format=3, file_version="1.2")
            las.xyz = np.array([[1., 2., 3.]])
            for name in ("TLS", "ULS"):
                las.write(p / f"{name}_norm.las")
            result = subprocess.run(
                [sys.executable, str(ROOT / "main.py"), "cloud", "--data", "."],
                cwd=tmp, capture_output=True, text=True, check=True,
            )
            self.assertIn("S14 TLS_norm 1", result.stdout)
            self.assertIn("S14 ULS_norm 1", result.stdout)

    def test_requirements_match(self):
        deps = (ROOT / "requirements.txt").read_text().splitlines()
        yml = (ROOT / "environment.yml").read_text().splitlines()
        self.assertEqual(deps, [line.strip()[2:] for line in yml if "==" in line])
