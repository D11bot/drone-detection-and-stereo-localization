"""Tests for the tracking filter on a synthetic two-camera scene."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereo_tracking import (Camera, Candidate, Instant, TrackingConfig, dropout_test,  # noqa: E402
                             run_track, triangulate)


def make_cameras():
    """Two cameras 8 m apart, 1.5 m above the ground, both looking north."""
    K = np.array([[1700., 0., 959.5], [0., 1700., 539.5], [0., 0., 1.]])
    R = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    return {name: Camera(K, R, -R @ np.array([x, 0., 1.5])) for name, x in (('left', 0.), ('right', 8.))}


def target(t):
    return np.array([4. + 3. * np.sin(.4 * t), 18. + 2. * np.cos(.3 * t), 5. + .5 * np.sin(.5 * t)])


def make_sequence(cameras, seconds=20., step=.2, seed=0):
    rng = np.random.default_rng(seed)
    instants, pixels = [], []
    for t in np.arange(0., seconds, step):
        point = target(t)
        instants.append(Instant(float(t), point + rng.normal(0., .03, 3)))
        pixels.append({name: cameras[name].project(point) + rng.normal(0., 1., 2) for name in cameras})
    return instants, pixels


class TriangulationTests(unittest.TestCase):
    def test_recovers_known_point(self):
        cameras = make_cameras()
        point = np.array([3., 15., 6.])
        estimate, error, angle, depth = triangulate(cameras['left'], cameras['right'],
                                                    cameras['left'].project(point), cameras['right'].project(point))
        self.assertLess(np.linalg.norm(estimate - point), 1e-6)
        self.assertLess(error, 1e-6)
        self.assertGreater(angle, 1.)
        self.assertGreater(depth, 0.)

    def test_point_behind_cameras_has_negative_depth(self):
        cameras = make_cameras()
        # Swapping the two pixels makes the rays diverge in front of the rig.
        point = np.array([4., 15., 6.])
        _, _, _, depth = triangulate(cameras['left'], cameras['right'],
                                     cameras['right'].project(point), cameras['left'].project(point))
        self.assertLess(depth, 0.)


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.cameras = make_cameras()
        self.instants, self.pixels = make_sequence(self.cameras)
        self.cfg = TrackingConfig(acceleration_noise=2., stereo_sd_m=.05)
        self.gap = range(40, 50)        # two seconds without a stereo point

    def with_gap(self, candidates):
        trial = list(self.instants)
        for i in self.gap:
            trial[i] = Instant(self.instants[i].time_s, None, candidates(i))
        return trial

    def gap_error(self, rows, key):
        return max(np.linalg.norm(rows[i][key] - target(self.instants[i].time_s)) for i in self.gap)

    def test_single_view_beats_prediction_alone(self):
        blind = run_track(self.with_gap(lambda i: {'left': [], 'right': []}), self.cameras, self.cfg)
        seen = run_track(self.with_gap(lambda i: {'left': [Candidate(self.pixels[i]['left'], 0., 'motion')]}),
                         self.cameras, self.cfg)
        self.assertTrue(all(seen[i]['source'] == 'single_view_left' for i in self.gap))
        self.assertTrue(all(blind[i]['source'] == 'prediction_only' for i in self.gap))
        self.assertLess(self.gap_error(seen, 'position_smoothed'), self.gap_error(blind, 'position_smoothed'))
        self.assertLess(self.gap_error(seen, 'position_smoothed'), .5)

    def test_smoothing_improves_on_the_causal_estimate(self):
        rows = run_track(self.with_gap(lambda i: {'left': [Candidate(self.pixels[i]['left'], 0., 'motion')]}),
                         self.cameras, self.cfg)
        self.assertLess(self.gap_error(rows, 'position_smoothed'), self.gap_error(rows, 'position'))
        self.assertLess(rows[45]['sd_smoothed'], rows[45]['sd'])

    def test_prediction_selects_the_true_pair(self):
        decoy = np.array([300., 200.])

        def candidates(i):
            return {'left': [Candidate(decoy, 0., 'motion'), Candidate(self.pixels[i]['left'], 0., 'motion')],
                    'right': [Candidate(self.pixels[i]['right'], 0., 'motion'), Candidate(decoy, 0., 'motion')]}
        rows = run_track(self.with_gap(candidates), self.cameras, self.cfg)
        self.assertTrue(all(rows[i]['source'] == 'stereo_by_prediction' for i in self.gap))
        self.assertLess(max(np.linalg.norm(rows[i]['fixed_position'] - target(self.instants[i].time_s))
                            for i in self.gap), .3)

    def test_range_from_box_width_limits_drift_along_the_ray(self):
        cfg = TrackingConfig(acceleration_noise=2., stereo_sd_m=.05, object_width_m={'left': .33})
        long_gap = range(40, 70)        # six seconds

        def trial(use_size):
            items = list(self.instants)
            for i in long_gap:
                point = target(self.instants[i].time_s)
                width = 1700. * .33 / self.cameras['left'].distance(point) if use_size else 0.
                items[i] = Instant(self.instants[i].time_s, None,
                                   {'left': [Candidate(self.pixels[i]['left'], width, 'box' if use_size else 'motion')]})
            return run_track(items, self.cameras, cfg)
        with_size, without = trial(True), trial(False)
        self.assertLess(with_size[55]['sd'], without[55]['sd'])

    def test_dropout_test_reports_errors_against_stereo(self):
        results = dropout_test(self.instants, [dict(left=p['left'], right=p['right']) for p in self.pixels],
                               self.cameras, self.cfg, gap_steps=(5,), stride=20)
        self.assertGreater(len(results), 0)
        self.assertTrue(all(np.isfinite(r['error_offline_m']) for r in results))
        self.assertLess(np.median([r['error_offline_m'] for r in results]), .3)


if __name__ == '__main__':
    unittest.main()
