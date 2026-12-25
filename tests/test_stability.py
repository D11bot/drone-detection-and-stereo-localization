"""Tests for the background registration used to check camera stability."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_camera_stability import features, phase_shift, register  # noqa: E402


def scene(shift_x=0, shift_y=0, size=(540, 960), seed=0):
    """A textured image whose content is moved by (shift_x, shift_y) pixels."""
    rng = np.random.default_rng(seed)
    canvas = cv2.GaussianBlur((rng.random((size[0] + 200, size[1] + 200)) * 255).astype(np.uint8), (0, 0), 3)
    for _ in range(300):
        x, y = rng.integers(0, size[1] + 200), rng.integers(0, size[0] + 200)
        cv2.circle(canvas, (int(x), int(y)), int(rng.integers(4, 18)), int(rng.integers(0, 255)), -1)
    y0, x0 = 100 - shift_y, 100 - shift_x
    return np.ascontiguousarray(canvas[y0:y0 + size[0], x0:x0 + size[1]])


class RegistrationTests(unittest.TestCase):
    def test_static_scene_has_no_shift(self):
        image = scene()
        result = register(features(image), features(image), image.shape)
        self.assertLess(abs(result['dx']) + abs(result['dy']), .1)

    def test_recovers_known_shift(self):
        reference, moved = scene(), scene(shift_x=12, shift_y=-30)
        result = register(features(reference), features(moved), reference.shape)
        self.assertAlmostEqual(result['dx'], 12., delta=.5)
        self.assertAlmostEqual(result['dy'], -30., delta=.5)
        self.assertAlmostEqual(result['scale'], 1., delta=.01)

    def test_phase_correlation_agrees(self):
        dx, dy = phase_shift(scene(), scene(shift_x=12, shift_y=-30))
        self.assertAlmostEqual(dx, 12., delta=1.)
        self.assertAlmostEqual(dy, -30., delta=1.)

    def test_band_restriction_still_registers(self):
        reference, moved = scene(), scene(shift_y=-20)
        result = register(features(reference), features(moved), reference.shape, rows=(360, 540))
        self.assertAlmostEqual(result['dy'], -20., delta=.5)


if __name__ == '__main__':
    unittest.main()
