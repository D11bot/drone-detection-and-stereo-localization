"""Tests for the error diagnostics on a made-up rig, where the cause of each error is known."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic_rig import GRID, detection_tables, flight, make_cameras  # noqa: E402
from stereo_recovery import Grid, Reference, baseline_positions, export_table  # noqa: E402
from diagnose_errors import (angle_table, box_size_tables, collect_points, fit_forced_separation, fit_pair,  # noqa: E402
                             offset_table, pixel_correction_table, separation, separation_table)


def reference_with(displacement):
    """Telemetry that reports the drone displaced from where it really is."""
    times = np.arange(0., 80., .1)
    truth = flight(times)
    return Reference(times, (truth + displacement(truth)).T)


LONG = Grid(30, 6, (('validation', 60, 180), ('test', 180, 900)))   # long enough for the range to vary


def positions_and_points(cameras, reference, grid=GRID):
    anchors, tracks = detection_tables(cameras, grid)
    positions = export_table(baseline_positions(anchors, tracks, cameras, reference, grid), grid, anchors)
    return positions, collect_points(positions, cameras, reference)


def reviewed_pairs(cameras, count=60, noise_px=1., seed=1):
    """Calibration pairs: the same export time seen by both cameras, each on its own clock."""
    rng = np.random.default_rng(seed)
    times = np.sort(rng.uniform(2., 60., count))
    rows = [[t, *(cameras['left'].project(flight(t + cameras['left'].export_to_srt_s)) + rng.normal(0, noise_px, 2)),
             *(cameras['right'].project(flight(t + cameras['right'].export_to_srt_s)) + rng.normal(0, noise_px, 2))]
            for t in times]
    return np.array(rows)


class OffsetTests(unittest.TestCase):
    def setUp(self):
        self.cameras = make_cameras()

    def test_points_agree_with_the_stored_positions(self):
        positions, points = positions_and_points(self.cameras, reference_with(lambda p: np.zeros(3)))
        self.assertEqual(len(points), int(positions.valid.sum()))
        np.testing.assert_allclose(points.e_norm.to_numpy(), positions.label_difference_3d_m.to_numpy(), atol=1e-9)
        np.testing.assert_allclose(points.range_stereo.to_numpy(), positions.range_left_m.to_numpy(), atol=1e-9)

    def test_constant_offset_is_separated_from_scatter(self):
        _, points = positions_and_points(self.cameras, reference_with(lambda p: np.array([0., .7, -.8])))
        row = offset_table(points).set_index('group').loc['test']
        self.assertAlmostEqual(row.mean_north_m, -.7, delta=.03)      # estimate minus telemetry
        self.assertAlmostEqual(row.mean_up_m, .8, delta=.03)
        self.assertGreater(row.offset_share, .97)
        self.assertLess(row.scatter_after_offset_m, .1)

    def test_fixed_distance_and_fixed_angle_are_told_apart(self):
        left = self.cameras['left'].centre

        def tilted(p):                                   # telemetry too low by 4% of the horizontal distance
            return np.column_stack([np.zeros(len(p)), np.zeros(len(p)), -.04 * np.hypot(*(p - left)[:, :2].T)])

        _, metric = positions_and_points(self.cameras, reference_with(lambda p: np.array([0., 0., -.8])), LONG)
        _, angular = positions_and_points(self.cameras, reference_with(tilted), LONG)
        a = angle_table(angular).set_index('split').loc['test']
        self.assertAlmostEqual(a.up_per_m_of_distance, .04, delta=.002)
        self.assertLess(a.up_rms_after_proportional_m, .5 * a.up_rms_after_constant_m)
        self.assertAlmostEqual(a.elevation_offset_deg, np.degrees(np.arctan(.04)), delta=.3)
        m = angle_table(metric).set_index('split').loc['test']
        self.assertLess(m.up_rms_after_constant_m, .5 * m.up_rms_after_proportional_m)
        reference = reference_with(lambda p: np.array([0., 0., -.8]))
        shifted = pixel_correction_table(metric, self.cameras, reference).set_index('split').loc['test']
        self.assertAlmostEqual(shifted.track_shift_up_m, .8, delta=.02)
        self.assertLess(shifted.rms_track_shift_px, .3 * shifted.rms_pixel_shift_px)
        self.assertLess(shifted.rms_track_shift_px, .05 * shifted.rms_none_px)


class ScaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cameras = make_cameras()
        cls.reference = reference_with(lambda p: np.zeros(3))
        cls.reviewed = reviewed_pairs(cls.cameras)
        cls.positions, cls.points = positions_and_points(cls.cameras, cls.reference)
        rows = []
        for frame in cls.positions.frame_index[::2]:
            for name, camera in cls.cameras.items():
                distance = np.linalg.norm(flight(frame / 30 + cls.cameras['left'].export_to_srt_s) - camera.centre)
                rows.append(dict(frame_index=frame, camera_id=name, width_px=camera.focal_px * .33 / distance,
                                 height_px=camera.focal_px * .12 / distance))
        cls.boxes = pd.DataFrame(rows)

    def test_free_refit_keeps_the_separation(self):
        info, pair = fit_pair(self.cameras, self.reviewed, self.reference)
        self.assertTrue(info['converged'])
        self.assertAlmostEqual(separation(pair), 8., delta=.6)

    def test_forced_separation_raises_the_residual_and_breaks_the_box_size(self):
        table = separation_table(self.cameras, self.reviewed, self.reference, [4.]).set_index('model')
        self.assertAlmostEqual(table.loc['forced 4 m', 'separation_m'], 4., places=8)
        self.assertGreater(table.loc['forced 4 m', 'median_both_px'], 3 * table.loc['free refit', 'median_both_px'])
        right, _ = box_size_tables(self.boxes, self.points, self.cameras)
        np.testing.assert_allclose(right.implied_width_m, .33, atol=.005)
        np.testing.assert_allclose(right.loglog_slope_width, -1., atol=.03)
        _, forced = fit_forced_separation(self.cameras, self.reviewed, self.reference, 4.)
        wrong, _ = box_size_tables(self.boxes, collect_points(self.positions, forced, self.reference), forced)
        self.assertTrue((np.abs(wrong.loglog_slope_width + 1.) > .15).all())


if __name__ == '__main__':
    unittest.main()
