"""Tests for the per-frame detections and the template tracker."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic_rig import BrightBlobModel, blank  # noqa: E402
from stereo_recovery import Grid  # noqa: E402
from detect_and_track import (TemplateTrack, anchor_row, detect_view, export_frames, process_camera,  # noqa: E402
                              video_settings)

GRID = Grid(30, 6, (('validation', 60, 90), ('test', 90, 120)))


def centre(tick):
    """The drone moves two pixels right and one down per frame."""
    return np.array([600. + 2. * tick, 300. + tick])


def frame(tick, level=220, extra=None):
    """Grey frame with the drone as a bright box. level 150 is too dim for the stand-in detector but can be tracked."""
    image = blank()
    for (x, y), shade in [(centre(tick), level)] + ([(extra, 220)] if extra is not None else []):
        cv2.rectangle(image, (int(x) - 15, int(y) - 6), (int(x) + 15, int(y) + 6), (shade,) * 3, -1)
    return image


def detector(image):
    return detect_view(BrightBlobModel(), image, 'cpu')


class TrackerTests(unittest.TestCase):
    def test_follows_the_drone_for_twelve_frames_then_stops(self):
        gray = lambda t: cv2.cvtColor(frame(t), cv2.COLOR_BGR2GRAY)
        track = TemplateTrack(gray(60), *centre(60), 31., 13., 60)
        for tick in range(61, 73):
            self.assertIsNotNone(track.step(gray(tick), tick))
            np.testing.assert_allclose(track.p, centre(tick), atol=1.)
        self.assertIsNone(track.step(gray(73), 73))

    def test_track_is_lost_when_the_drone_is_gone(self):
        gray = cv2.cvtColor(frame(60), cv2.COLOR_BGR2GRAY)
        track = TemplateTrack(gray, *centre(60), 31., 13., 60)
        self.assertIsNone(track.step(cv2.cvtColor(blank(), cv2.COLOR_BGR2GRAY), 61))


class DetectionTests(unittest.TestCase):
    def test_a_box_is_kept_only_when_there_is_exactly_one(self):
        one = np.array([[10., 20., 40., 32., .8, 0.]], np.float32)
        self.assertEqual(anchor_row('left', 6, one), ['left', 6, 25., 26., 30., 12., np.float32(.8), 1])
        two = np.vstack([one, one + 100])
        row = anchor_row('left', 6, two)
        self.assertTrue(np.isnan(row[2:7]).all())
        self.assertEqual(row[-1], 2)
        self.assertEqual(anchor_row('left', 6, np.empty((0, 6)))[-1], 0)

    def test_whole_frame_and_tiles_give_one_box_per_drone(self):
        boxes = detector(frame(100))                 # the box lies in two overlapping tiles and in the whole frame
        self.assertEqual(len(boxes), 1)
        np.testing.assert_allclose((boxes[0, :2] + boxes[0, 2:4]) / 2, centre(100), atol=1.)

    def test_tables_for_one_camera(self):
        def frames():
            for tick in range(60, 120):
                if tick == 72:
                    yield tick, frame(tick, extra=(1500., 800.))     # a second object: two detections
                else:
                    yield tick, frame(tick, level=150 if 66 <= tick < 90 else 220)
        anchors, tracks = process_camera('left', frames(), detector, GRID)
        anchors, tracks = anchors.set_index('tick'), tracks.set_index('tick')
        self.assertEqual(list(anchors.index), list(range(60, 120, 6)))
        self.assertEqual(anchors['count'].to_dict(), {60: 1, 66: 0, 72: 2, 78: 0, 84: 0, 90: 1, 96: 1, 102: 1, 108: 1, 114: 1})
        np.testing.assert_allclose(anchors.loc[60, ['x', 'y']].to_numpy(float), centre(60), atol=1.)
        self.assertTrue(np.isnan(anchors.loc[72, 'x']))              # ambiguous frame: no box is reported
        self.assertEqual(tracks.origin[60], 'yolo')
        self.assertEqual(set(tracks.origin.loc[61:72]), {'track'})       # followed for 12 frames without a detection
        self.assertEqual(tracks.anchor[72], 60)
        self.assertEqual(set(tracks.origin.loc[73:89]), {'missing'})
        self.assertTrue(np.isnan(tracks.x[80]))
        self.assertEqual(tracks.origin[90], 'yolo')                  # first frame of the next split starts fresh
        for tick in (65, 71, 95, 119):
            np.testing.assert_allclose(tracks.loc[tick, ['x', 'y']].to_numpy(float), centre(tick), atol=2.)

    def test_a_track_does_not_cross_a_split_boundary(self):
        def frames():
            for tick in range(84, 96):
                yield tick, frame(tick, level=220 if tick == 84 else 150)
        _, tracks = process_camera('left', frames(), detector, GRID)
        tracks = tracks.set_index('tick')
        self.assertEqual(tracks.origin[89], 'track')
        self.assertEqual(set(tracks.origin.loc[90:95]), {'missing'})


class FileTests(unittest.TestCase):
    def test_only_the_video_settings_are_read_from_the_camera_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'camera_parameters.json'
            path.write_text(json.dumps({'left': {'export_frame_offset': 7}, 'right': {'image_size': [1280, 720]}}))
            settings = video_settings(path)
        self.assertEqual(settings['left'], dict(frame_offset=7, image_size=(1920, 1080)))
        self.assertEqual(settings['right'], dict(frame_offset=0, image_size=(1280, 720)))

    def test_frames_come_in_order_and_a_gap_is_an_error(self):
        import av
        grid = Grid(30, 6, (('validation', 6, 18), ('test', 18, 30)))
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
                original = [f.to_ndarray(format='bgr24') for f in movie.decode(video=0)]
            frames = list(export_frames(path, 4, (64, 48), grid))
            self.assertEqual([tick for tick, _ in frames], list(range(6, 30)))
            for tick, image in frames:
                np.testing.assert_array_equal(image, original[tick + 4])
            with self.assertRaises(ValueError):                      # the clip ends before frame 60
                list(export_frames(path, 4, (64, 48), Grid(30, 6, (('validation', 6, 18), ('test', 18, 60)))))


if __name__ == '__main__':
    unittest.main()
