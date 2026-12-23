"""Regression checks for the archived 4x path. No acquisition files required."""

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import torch

from reference import configuration, run
from research_layers import LedArrayV4


class TestReference(unittest.TestCase):
    def test_spiral_and_rounding(self):
        cfg = configuration(1, "cpu")
        self.assertEqual(cfg.CTFsize, 85)
        leds = LedArrayV4(cfg)
        leds.createIlluminationAngle()
        self.assertEqual(len(leds.numxy_center), 121)
        np.testing.assert_array_equal(leds.numxy_center[:5],
                                      [[511, 511], [511, 528], [495, 528], [495, 511], [495, 495]])

    def test_simulation_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            amp, phase = Path(tmp) / "amp.png", Path(tmp) / "phase.png"
            y, x = np.indices((256, 256))
            self.assertTrue(cv2.imwrite(str(amp), (40 + x % 180).astype(np.uint8)))
            self.assertTrue(cv2.imwrite(str(phase), y.astype(np.uint8)))
            result = run(1, "cuda" if torch.cuda.is_available() else "cpu",
                         amplitude=amp, phase=phase)
            self.assertEqual(result["field"].shape, (1024, 1024))
            self.assertEqual(result["loss"].shape, (1,))
            self.assertTrue(np.isfinite(result["loss"]).all())


if __name__ == "__main__":
    unittest.main()
