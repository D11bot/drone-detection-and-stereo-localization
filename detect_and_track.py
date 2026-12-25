"""Per-frame detections and short image tracks from the two videos.

This is the first step of the 5 Hz pipeline; stereo_recovery.py starts from
its two tables. On every evaluated frame the detector runs on the whole frame
and on overlapping tiles (yolo_anchors.csv). In the frames between, a small
template tracker follows the drone by normalised cross-correlation, for at
most 0.4 s after the last detection (tracks.csv). No camera geometry and no
telemetry are used here.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import time

import cv2
import numpy as np
import pandas as pd

from stereo_recovery import Grid, combine_boxes

ANCHOR_COLUMNS = ['camera', 'tick', 'x', 'y', 'w', 'h', 'conf', 'count']
TRACK_COLUMNS = ['camera', 'tick', 'x', 'y', 'origin', 'anchor']


def video_settings(path):
    """Frames cut from the start of each original video, and the frame size, from camera_parameters.json."""
    models = json.loads(Path(path).read_text(encoding='utf-8'))
    return {name: dict(frame_offset=int(models[name].get('export_frame_offset', 0)),
                       image_size=tuple(models[name].get('image_size', (1920, 1080)))) for name in ('left', 'right')}


def export_frames(path, frame_offset, image_size, grid):
    """Yield (tick, image) for every export frame of the evaluated intervals, in order.

    A missing or repeated frame raises an error, so it cannot shift the time base.
    """
    import av
    expected = grid.first
    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        stream.codec_context.thread_type = 'AUTO'
        movie.seek(int(((expected + frame_offset) / grid.rate_hz - .2) / stream.time_base), stream=stream)
        for frame in movie.decode(video=0):
            tick = round(grid.rate_hz * frame.pts * stream.time_base) - frame_offset
            if tick < grid.first:
                continue
            if tick >= grid.last:
                break
            if tick != expected or (frame.width, frame.height) != tuple(image_size):
                raise ValueError(f'{path}: expected frame {expected} at {image_size}, got {tick}')
            yield tick, frame.to_ndarray(format='bgr24')
            expected += 1
        if expected != grid.last:
            raise ValueError(f'{path}: video ended at frame {expected}')


def detect_view(model, image, device, conf=.25):
    """Detector on the whole 1080p frame and on 640 px tiles, merged into one box list."""
    origins = [(x, y) for y in (0, 440) for x in (0, 512, 1024, 1280)]   # 20% nominal overlap, last tile flush with the edge
    tiles = [image[y:y + 640, x:x + 640].copy() for x, y in origins]
    options = dict(device=device, half=False, rect=True, verbose=False, save=False, conf=conf, iou=.70, max_det=300)
    whole = model.predict(image, imgsz=1280, **options)[0]
    parts = [whole.boxes.data.cpu().numpy()]
    for (x, y), prediction in zip(origins, model.predict(tiles, imgsz=960, **options), strict=True):
        b = prediction.boxes.data.cpu().numpy().copy()
        b[:, :4] += (x, y, x, y)
        b[:, :4] = np.clip(b[:, :4], 0, (1920, 1080, 1920, 1080))
        parts.append(b)
    return combine_boxes(np.concatenate(parts))


def anchor_row(camera, tick, boxes):
    """One row per evaluated frame. The box is kept only when the detector returned exactly one."""
    values = [np.nan] * 5
    if len(boxes) == 1:
        x1, y1, x2, y2, conf, _ = boxes[0]
        values = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, conf]
    return [camera, tick, *values, len(boxes)]


def _patch(image, x, y, w, h):
    return cv2.getRectSubPix(image, (int(w), int(h)), (float(x), float(y)))


class TemplateTrack:
    """Follows one detection through the next frames of the same camera.

    The template taken at the detection and the template of the previous frame
    are both matched by normalised cross-correlation inside a small search
    window around the predicted position. The track ends when the match is
    weak, or 12 frames (0.4 s) after the detection.
    """
    max_frames = 12

    def __init__(self, image, x, y, w, h, tick):
        x, y, w, h = float(x), float(y), float(w), float(h)
        self.p, self.v, self.w, self.h = np.array([x, y]), np.zeros(2), w, h
        self.tw, self.th = max(14, int(round(w * 1.08))), max(10, int(round(h * 1.26)))
        self.base = self.prev = _patch(image, x, y, self.tw, self.th)
        self.key = tick

    def step(self, image, tick):
        """Move to the best match in this frame. Returns the two correlation values, or None when the track is lost."""
        if tick - self.key > self.max_frames:
            return None
        predicted = self.p + self.v                 # motion places the search window, it is never reported itself
        r = 42 if tick == self.key + 1 else 18
        search = _patch(image, *predicted, self.tw + 2 * r, self.th + 2 * r)
        n = cv2.matchTemplate(search, self.prev, cv2.TM_CCOEFF_NORMED)
        a = cv2.matchTemplate(search, self.base, cv2.TM_CCOEFF_NORMED)
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        score = .66 * n + .34 * a - .105 * (xx ** 2 + yy ** 2) / r ** 2
        iy, ix = np.unravel_index(score.argmax(), score.shape)
        if n[iy, ix] < .40 or a[iy, ix] < .13 or score[iy, ix] < .38:
            return None
        location = predicted + np.array([ix - r, iy - r], float)
        for k, b, j in ((0, score[iy, :], ix), (1, score[:, ix], iy)):      # parabolic sub-pixel correction
            if 0 < j < 2 * r:
                location[k] += np.clip(.5 * (b[j + 1] - b[j - 1]) / max(1e-6, 2 * b[j] - b[j - 1] - b[j + 1]), -.5, .5)
        height, width = image.shape[:2]
        if not (1 <= location[0] < width - 1 and 1 <= location[1] < height - 1):
            return None
        self.v = .3 * self.v + .7 * (location - self.p)
        self.p = location
        self.prev = _patch(image, *location, self.tw, self.th)
        return float(n[iy, ix]), float(a[iy, ix])


def process_camera(camera, frames, detect, grid, log=None):
    """Detections on the evaluation grid and image tracks at every frame, for one camera.

    frames yields (tick, BGR image) for every frame in order. detect maps an
    image to a box list (x1, y1, x2, y2, confidence, class). A track starts at
    every frame with exactly one detection and never crosses a split boundary.
    """
    starts = {lo for _, lo, _ in grid.splits}
    anchors, tracks, track, started = [], [], None, time.perf_counter()
    for tick, image in frames:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if tick in starts:
            track = None
        origin, anchor = 'missing', None
        if tick % grid.step == 0:
            anchors.append(anchor_row(camera, tick, detect(image)))
            if anchors[-1][-1] == 1:
                anchor = anchors[-1][2:6]
            if log and len(anchors) % 50 == 0:
                log(f'{camera}: {len(anchors)} frames detected, {tick / grid.rate_hz:.1f} s of video, '
                    f'{time.perf_counter() - started:.0f} s elapsed')
        if anchor is not None:
            track, origin = TemplateTrack(gray, *anchor, tick), 'yolo'
        elif track is not None:
            if track.step(gray, tick) is None:
                track = None
            else:
                origin = 'track'
        row = dict(camera=camera, tick=tick, x=np.nan, y=np.nan, origin=origin, anchor=-1)
        if track is not None:
            row.update(x=track.p[0], y=track.p[1], anchor=track.key)
        tracks.append(row)
    table = pd.DataFrame(anchors, columns=ANCHOR_COLUMNS)
    table[ANCHOR_COLUMNS[2:7]] = table[ANCHOR_COLUMNS[2:7]].astype('float64')
    return table, pd.DataFrame(tracks, columns=TRACK_COLUMNS)


def load_models(weights):
    """One detector per camera: on two GPUs when there are two, else on one GPU or the CPU."""
    import torch
    from ultralytics import YOLO
    count = torch.cuda.device_count()
    devices = [0, 1] if count >= 2 else [0, 0] if count == 1 else ['cpu', 'cpu']
    return [(YOLO(str(weights)), device) for device in devices]


def run(videos, settings, models, grid, conf=.25, log=print):
    """Both cameras, each with its own detector. Returns the two tables with the left camera first."""
    def work(item):
        (camera, path), (model, device) = item
        frames = export_frames(path, settings[camera]['frame_offset'], settings[camera]['image_size'], grid)
        return process_camera(camera, frames, lambda image: detect_view(model, image, device, conf), grid, log)

    jobs = list(zip(videos.items(), models))
    parallel = len({device for _, device in models}) > 1
    with ThreadPoolExecutor(max_workers=2 if parallel else 1) as pool:
        results = list(pool.map(work, jobs))
    return (pd.concat([r[0] for r in results], ignore_index=True), pd.concat([r[1] for r in results], ignore_index=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--camera-parameters', required=True,
                        help='camera_parameters.json; only export_frame_offset and image_size are read')
    parser.add_argument('--left-video', required=True)
    parser.add_argument('--right-video', required=True)
    parser.add_argument('--weights', required=True, help='detector checkpoint (.pt)')
    parser.add_argument('--confidence', type=float, default=.25)
    parser.add_argument('--validation-start-s', type=float, default=125.)
    parser.add_argument('--validation-end-s', type=float, default=166.)
    parser.add_argument('--test-end-s', type=float, default=208.)
    parser.add_argument('--output-dir', default='outputs/detections')
    args = parser.parse_args()

    grid = Grid.from_seconds(30, 6, args.validation_start_s, args.validation_end_s, args.test_end_s)
    videos = {'left': args.left_video, 'right': args.right_video}
    anchors, tracks = run(videos, video_settings(args.camera_parameters), load_models(args.weights), grid, args.confidence)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    anchors.to_csv(out / 'yolo_anchors.csv', index=False)
    tracks.to_csv(out / 'tracks.csv', index=False)
    summary = {camera: dict(frames_detected=int((anchors.camera == camera).sum()),
                            detections_per_frame={str(k): int(v) for k, v in
                                                  anchors[anchors.camera == camera]['count'].value_counts().sort_index().items()},
                            track_origin={str(k): int(v) for k, v in
                                          tracks[tracks.camera == camera].origin.value_counts().items()})
               for camera in videos}
    (out / 'detection_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
