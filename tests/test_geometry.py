import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from forestreg.geometry import apply, rigid, proposals, fpfh


class Geometry(unittest.TestCase):
    def test_outliers(self):
        rng = np.random.default_rng(12)
        src = rng.normal(size=(120, 3)) * 4
        T = np.eye(4)
        T[:3, :3] = Rotation.from_rotvec([.23, .11, -.3]).as_matrix()
        T[:3, 3] = [3, 5, -1]
        target = apply(src, T)
        np.testing.assert_allclose(rigid(src, target), T, atol=1e-9)
        target[:70] = rng.normal(size=(70, 3))
        options = proposals(src, target, rng, trials=1000)
        self.assertLess(min(np.linalg.norm(m-T) for m in options), 1e-8)

    def test_fpfh(self):
        p = np.random.default_rng(7).normal(size=(300, 3))
        x, f = fpfh(p, .6)
        self.assertEqual(f.shape, (len(x), 33))
        self.assertGreater(len(x), 200)
        np.testing.assert_allclose(f.sum(1), 6)
