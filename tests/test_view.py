import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
from matplotlib.backend_bases import KeyEvent
import matplotlib.pyplot as plt
import numpy as np

from forestreg.view import interactive, STAGES


class Viewer(unittest.TestCase):
    def test_controls(self):
        p = np.random.default_rng(0).normal(size=(100, 3))
        report = {"matrices": {k: np.eye(4) for k in STAGES}}
        with patch.object(plt, "show"):
            interactive("S14", p, p, report)
        fig = plt.gcf()
        try:
            for k, stage, n in zip("123tutu", (*STAGES, *(["final"] * 4)), (2, 2, 2, 1, 0, 1, 2)):
                evt = KeyEvent("key_press_event", fig.canvas, key=k)
                fig.canvas.callbacks.process(evt.name, evt)
                self.assertIn(stage, fig.axes[0].get_title())
                self.assertEqual(len(fig.axes[0].collections), n)
        finally:
            plt.close(fig)
