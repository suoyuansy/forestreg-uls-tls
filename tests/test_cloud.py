import tempfile
import unittest
from pathlib import Path

import laspy
import numpy as np

from forestreg.cloud import centroids, pairs, read


class TestCloud(unittest.TestCase):
    def test_weighted_merge(self):
        xyz = np.array([[.01, 0, 0], [.02, 0, 0], [.09, 0, 0], [-.1, 0, 0]])
        for chunk in (1, 2, 3, 4):
            got = centroids((xyz[i:i+chunk] for i in range(0, 4, chunk)), .1)
            np.testing.assert_allclose(got[:, 0], [-.1, .04])

    def test_scaled_coordinates_and_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            folder = data / "LowDifficulty/S14"
            folder.mkdir(parents=True)
            header = laspy.LasHeader(point_format=3, version="1.2")
            header.offsets = np.array([10., -1., 0.])
            las = laspy.LasData(header)
            las.xyz = np.array([[10., 0., 1.], [10.1, 0., 1.]])
            las.write(folder / "TLS_norm.las")
            self.assertFalse(pairs(data))
            las.write(folder / "ULS_norm.las")
            path = pairs(data)["S14"][0]
            np.testing.assert_allclose(read(path, chunk=1, cache=data), [[10.05, 0, 1]])
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                pairs(data)

