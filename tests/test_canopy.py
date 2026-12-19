import unittest

import numpy as np

from forestreg.canopy import coarse, rotation
from forestreg.geometry import apply


def stand():
    # Asymmetric clumps over a sampled horizontal surface.
    ij = np.indices((40, 48)).reshape(2, -1).T
    floor = np.column_stack((.5*ij, np.zeros(len(ij))))
    xy = np.array([[2., 4.], [6., 12.], [5., 17.], [13., 2.], [9., 6.], [14., 9.]])
    rows = [floor]
    for i, center in enumerate(xy):
        for z in np.arange(1.5, 6+i, .25):
            rows.append(np.r_[center, z][None, :])
    return np.vstack(rows)


class Canopy(unittest.TestCase):
    def test_direction_rotation_and_translation(self):
        p = stand()
        T = np.eye(4)
        T[:2, :2] = rotation(np.pi/2)
        T[:3, 3] = [33., -12.5, 4.5]
        estimated, log = coarse(p, apply(p, T))
        np.testing.assert_allclose(estimated, T, atol=1e-6)
        self.assertGreater(log['correlation'], .99)

    def test_partial_overlap(self):
        p = stand()
        q = p[p[:, 0] < 17] + [7., -9., -1.]
        T, _ = coarse(p, q)
        np.testing.assert_allclose(T[:3, 3], [7., -9., -1.], atol=.35)
        self.assertLess(np.linalg.norm(T[:3, :3] - np.eye(3)), .03)

    def test_no_contrast(self):
        p = stand()
        with self.assertRaisesRegex(ValueError, "contrast"):
            coarse(p[p[:, 2] == 0], p)

    def test_grid_budget(self):
        with self.assertRaisesRegex(ValueError, "budget"):
            coarse(np.array([[0., 0., 0.], [1e5, 1e5, 1.]]), stand())
