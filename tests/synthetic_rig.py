"""A made-up two-camera rig, flight path and detector for the tests. No real measurements."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereo_recovery import CameraModel, Grid, Reference  # noqa: E402

GRID = Grid(30, 6, (('validation', 60, 180), ('test', 180, 300)))


def look_at(centre, target, focal=1700., clock=0.):
    """Camera at `centre` looking at `target`, image x to the right and y down."""
    centre, target = np.asarray(centre, float), np.asarray(target, float)
    forward = (target - centre) / np.linalg.norm(target - centre)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    R = np.vstack([right, np.cross(forward, right), forward])
    K = np.array([[focal, 0., 959.5], [0., focal, 539.5], [0., 0., 1.]])
    return CameraModel(K, R, -R @ centre, clock)


def make_cameras(separation=8., left_clock=1.0, right_clock=1.06):
    aim = [0., 20., 6.]
    return {'left': look_at([-separation / 2, 0., 1.5], aim, 1700., left_clock),
            'right': look_at([separation / 2, 0., 1.5], aim, 1650., right_clock)}


def flight(t):
    t = np.asarray(t, float)
    return np.stack([3. * np.sin(.4 * t), 20. + 2. * np.cos(.3 * t), 6. + np.sin(.5 * t)], axis=-1)


def make_reference(seconds=30., offset=(0., 0., 0.)):
    """Telemetry of the flight, optionally displaced from where the drone really is."""
    times = np.arange(0., seconds, .1)
    return Reference(times, (flight(times) + np.asarray(offset, float)).T)


def pixel(camera, tick, rate=30):
    """Where the drone appears in a camera at one of its export frames."""
    return camera.project(flight(tick / rate + camera.export_to_srt_s))


def detection_tables(cameras, grid=GRID, width_px=30.):
    """Detections on the evaluation grid (anchors) and image tracks at every frame, both without gaps."""
    anchors, tracks = [], []
    for name, camera in cameras.items():
        for tick in range(grid.first, grid.last):
            x, y = pixel(camera, tick)
            tracks.append(dict(camera=name, tick=tick, x=x, y=y))
            if tick % grid.step == 0:
                anchors.append(dict(camera=name, tick=tick, x=x, y=y, count=1, w=width_px))
    return pd.DataFrame(anchors), pd.DataFrame(tracks)


def blank(level=80):
    return np.full((1080, 1920, 3), level, np.uint8)


def frame_with_blob(centre, size=(30, 12), level=220):
    image = blank()
    x0, y0 = int(round(centre[0] - size[0] / 2)), int(round(centre[1] - size[1] / 2))
    cv2.rectangle(image, (x0, y0), (x0 + size[0], y0 + size[1]), (level, level, level), -1)
    return image


class _Boxes:
    def __init__(self, data):
        self.data, self._array = self, data

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class _Result:
    def __init__(self, data):
        self.boxes = _Boxes(data)


class BrightBlobModel:
    """Stands in for the detector: one box around every bright blob."""

    def predict(self, source, **options):
        images = source if isinstance(source, list) else [source]
        results = []
        for image in images:
            mask = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) > 200).astype('uint8')
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            rows = [[x, y, x + w, y + h, .6, 0.] for x, y, w, h, area in stats[1:] if area >= 40]
            results.append(_Result(np.array(rows, float).reshape(-1, 6)))
        return results
