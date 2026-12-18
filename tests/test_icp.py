import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from forestreg.geometry import apply
from forestreg.register import refine


class ICP(unittest.TestCase):
    def test_known_pose(self):
        rng = np.random.default_rng(2)
        p = rng.normal(size=(3000, 3))
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        p *= [4, 3, 1]
        T = np.eye(4)
        T[:3, :3] = Rotation.from_rotvec([.03, -.04, .05]).as_matrix()
        T[:3, 3] = [.12, -.04, .08]
        pred, log = refine(p, apply(p, T), np.eye(4), .5, 30)
        np.testing.assert_allclose(pred, T, atol=1e-5)
        self.assertEqual(log['status'], 'converged')
