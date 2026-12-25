"""Tests for the 5 Hz stereo evaluation and the recovery of failed instants."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic_rig import (GRID, BrightBlobModel, blank, detection_tables, frame_with_blob, make_cameras,  # noqa: E402
                           make_reference, pixel)
from stereo_recovery import (Detector, Grid, align_right, baseline_positions, build_candidates,  # noqa: E402
                             candidate_rows, combine_boxes, failed_instants, fill_short_gaps, load_cameras,
                             median_background, motion_peaks, motion_regions, read_frames, recover,
                             right_frame_shift, summarise)


def drop(table, camera, ticks):
    """Remove the pixel of some frames; the row stays, as it does for a frame without a detection."""
    table = table.copy()
    hit = (table.camera == camera) & table.tick.isin(list(ticks))
    table.loc[hit, ['x', 'y']] = np.nan
    if 'count' in table:
        table.loc[hit, 'count'] = 0
    return table


class PairingTests(unittest.TestCase):
    def setUp(self):
        self.cameras, self.reference = make_cameras(), make_reference()
        self.anchors, self.tracks = detection_tables(self.cameras)

    def test_right_pixel_is_interpolated_or_taken_from_the_nearest_frame(self):
        times, pixels = np.array([1.0, 1.2, 2.0]), np.array([[0., 0.], [10., 20.], [50., 60.]])
        value, used, weight, residual = align_right(times, pixels, 1.05, gap_limit=.4, nearest_limit=.1)
        np.testing.assert_allclose(value, [2.5, 5.])
        self.assertEqual((used, residual), ([0, 1], 0.))
        value, used, _, residual = align_right(times, pixels, 1.95, gap_limit=.4, nearest_limit=.1)
        np.testing.assert_allclose(value, [50., 60.])
        self.assertAlmostEqual(residual, .05)
        self.assertIsNone(align_right(times, pixels, 1.6, gap_limit=.4, nearest_limit=.1))

    def test_complete_detections_give_the_flight_path(self):
        table = baseline_positions(self.anchors, self.tracks, self.cameras, self.reference, GRID)
        self.assertEqual(len(table), 40)
        self.assertTrue(table.valid.all())
        self.assertEqual(set(table.source), {'aligned_stereo'})
        # The first frame of a split has no earlier right detection in that split, so it takes the nearest one.
        first = table.tick.isin([60, 180])
        self.assertEqual(set(table.right_alignment_method[first]), {'nearest_detection_with_residual_time_error'})
        self.assertEqual(set(table.right_alignment_method[~first]), {'linear_interpolation_of_two_observed_detections'})
        self.assertLess(table.label_difference_3d_m[~first].max(), .02)
        self.assertEqual(summarise(table, GRID)['test']['coverage_pct'], 100.)

    def test_short_gap_is_interpolated_only_between_close_neighbours(self):
        anchors = drop(self.anchors, 'left', [96, 132, 138])
        filled = fill_short_gaps(anchors, GRID).set_index(['camera', 'tick'])
        self.assertTrue(filled.loc[('left', 96), 'filled'])
        np.testing.assert_allclose(filled.loc[('left', 96), ['x', 'y']].to_numpy(float),
                                   pixel(self.cameras['left'], 96), atol=2.)
        self.assertFalse(filled.loc[('left', 132), 'filled'])     # neighbours 126 and 144 are 0.6 s apart
        table = baseline_positions(anchors, drop(self.tracks, 'left', range(90, 145)), self.cameras, self.reference, GRID)
        self.assertEqual(table.at[96, 'source'], 'short_interpolation')
        self.assertFalse(table.at[132, 'valid'])

    def test_image_track_fills_an_instant_seen_by_one_detector_only(self):
        anchors = drop(self.anchors, 'right', [114, 120])
        table = baseline_positions(anchors, self.tracks, self.cameras, self.reference, GRID)
        self.assertEqual(table.at[120, 'source'], 'video_fallback')
        self.assertTrue(table.at[120, 'valid'])
        without_track = baseline_positions(anchors, drop(self.tracks, 'right', range(100, 130)), self.cameras,
                                           self.reference, GRID)
        self.assertEqual(without_track.at[120, 'status'], 'no_close_time_aligned_right_detection')


class CandidateTests(unittest.TestCase):
    def test_overlapping_boxes_are_merged(self):
        boxes = np.array([[10., 10., 50., 30., .9, 0.], [12., 11., 52., 31., .5, 0.], [30., 12., 70., 32., .4, 0.],
                          [300., 300., 340., 320., .3, 0.]])
        merged = combine_boxes(boxes)
        self.assertEqual(len(merged), 2)
        np.testing.assert_allclose(merged[0], [10., 10., 70., 32., .9, 0.])

    def test_motion_region_is_found_at_the_blob(self):
        background = median_background([blank(), blank(), blank()])
        frame = frame_with_blob((700., 400.))
        peaks = motion_peaks(frame, background)
        regions = motion_regions(frame, background, peaks)
        self.assertEqual(len(regions), 1)
        np.testing.assert_allclose((regions[0, :2] + regions[0, 2:4]) / 2, [700., 400.], atol=2.)
        self.assertEqual(len(motion_peaks(blank(), background)), 0)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.cameras, self.reference = make_cameras(), make_reference()
        anchors, tracks = detection_tables(self.cameras)
        self.lost = [120, 210, 240]
        for name in ('left', 'right'):
            anchors = drop(anchors, name, self.lost)
            tracks = drop(tracks, name, [t + d for t in self.lost for d in range(-5, 6)])
        self.base = baseline_positions(anchors, tracks, self.cameras, self.reference, GRID)
        self.shift = right_frame_shift(self.cameras, GRID)
        self.miss = failed_instants(self.base, self.shift, GRID)

    def run_recovery(self, frames):
        backgrounds = {(name, split): median_background([blank()] * 3) for name in frames for split in ('validation', 'test')}
        jobs = sorted({(name, tick) for t in self.miss for name, tick in (('left', t), ('right', t + self.shift))})
        candidates = build_candidates(jobs, frames, backgrounds, [Detector(BrightBlobModel(), 'cpu')], GRID,
                                      log=lambda text: None)
        return recover(self.base, self.cameras, self.reference, GRID, candidates, self.miss, self.shift), candidates

    def frames(self, wrong_right=()):
        frames = {'left': {}, 'right': {}}
        for t in self.miss:
            frames['left'][t] = frame_with_blob(pixel(self.cameras['left'], t))
            right = pixel(self.cameras['right'], t + self.shift)
            frames['right'][t + self.shift] = frame_with_blob(right + (0., 150.) if t in wrong_right else right)
        return frames

    def test_failed_instants_are_the_ones_without_detections(self):
        self.assertEqual(self.shift, -2)
        self.assertEqual(self.miss, self.lost)

    def test_motion_candidates_recover_the_failed_instants(self):
        table, candidates = self.run_recovery(self.frames())
        self.assertTrue(table.valid.all())
        self.assertEqual(set(table.loc[self.lost, 'source']), {'stereo_recovery_M'})
        self.assertLess(table.loc[self.lost, 'label_difference_3d_m'].max(), .15)
        np.testing.assert_allclose(table.loc[self.lost, 'right_time_residual_s'].to_numpy(float), -2 / 30 + .06, atol=1e-9)
        untouched = table.index.difference(self.lost)
        pd.testing.assert_frame_equal(table.loc[untouched], self.base.loc[untouched], check_dtype=False)
        rows = pd.DataFrame(candidate_rows(candidates, self.miss, self.shift))
        self.assertEqual(set(rows.frame_index), set(self.lost))
        self.assertEqual(set(rows.kind), {'box', 'motion'})

    def test_a_candidate_off_the_epipolar_line_is_not_accepted(self):
        table, _ = self.run_recovery(self.frames(wrong_right=[210]))
        self.assertFalse(table.at[210, 'valid'])
        self.assertTrue(np.isnan(table.at[210, 'estimate_east_m']))
        self.assertTrue(table.at[120, 'valid'] and table.at[240, 'valid'])


class FileTests(unittest.TestCase):
    def test_camera_file_round_trip(self):
        cameras = make_cameras()
        models = {name: dict(K=c.K.tolist(), R_world_to_camera=c.R.tolist(), t_world_to_camera=c.t.tolist(),
                             export_to_srt_s=c.export_to_srt_s, export_frame_offset=7) for name, c in cameras.items()}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'camera_parameters.json'
            path.write_text(__import__('json').dumps(models))
            loaded = load_cameras(path)
        np.testing.assert_allclose(loaded['right'].centre, cameras['right'].centre)
        self.assertEqual((loaded['left'].frame_offset, loaded['left'].focal_px), (7, 1700.))

    def test_frames_are_read_by_export_frame_number(self):
        import av
        grid = Grid(30, 6, (('validation', 6, 18), ('test', 18, 30)))
        camera = make_cameras()['left']
        camera.frame_offset, camera.image_size = 4, (64, 48)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'clip.mp4')
            with av.open(path, 'w') as movie:
                stream = movie.add_stream('mpeg4', rate=30)
                context = stream.codec_context
                context.width, context.height, context.pix_fmt = 64, 48, 'yuv420p'
                for number in range(40):
                    image = np.full((48, 64, 3), 5 * number + 20, np.uint8)
                    for packet in stream.encode(av.VideoFrame.from_ndarray(image, format='bgr24')):
                        movie.mux(packet)
                for packet in stream.encode():
                    movie.mux(packet)
            with av.open(path) as movie:
                original = [frame.to_ndarray(format='bgr24') for frame in movie.decode(video=0)]
            frames = read_frames(path, camera, {6, 12, 29}, grid)
        self.assertEqual(set(frames), {6, 12, 29})
        for tick, image in frames.items():       # export frame = original frame minus the frames cut at the start
            np.testing.assert_array_equal(image, original[tick + 4])
        self.assertGreater(float(original[33].mean()) - float(original[16].mean()), 50.)


if __name__ == '__main__':
    unittest.main()
