"""Stereo localization on a 5 Hz grid, with recovery of the instants that failed.

I use this once the two cameras are calibrated. It pairs the per-frame
detections of the two videos, triangulates them on a 5 Hz grid, and then tries
to recover the instants without an accepted point. For those it decodes the
frames again, proposes candidates from background subtraction and from a
low-threshold detector pass, pairs them with the epipolar constraint, and keeps
a recovered point only if it lies close to neighbouring accepted points.
Telemetry is used for scoring. It is never used to choose or match candidates.

Camera parameters are read from a file that is not part of the repository
(see examples/camera_parameters.example.json for the layout).
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import time

import cv2
import numpy as np
import pandas as pd

from stereo_tracking import Camera

ACCEPTED = 'gps_calibrated_exploratory'
AXES = ['estimate_east_m', 'estimate_north_m', 'estimate_dji_relative_height_m']
MEASURED = ['label_difference_3d_m', 'stereo_reprojection_max_px', 'ray_angle_deg', 'right_source_frame_indices',
            'right_alignment_method', 'right_time_residual_s', 'right_interpolation_weight', 'left_x_px', 'left_y_px',
            'aligned_right_x_px', 'aligned_right_y_px', 'range_left_m', 'range_right_m', 'range_midpoint_m',
            'range_left_ref_m', 'range_left_absdiff_m']
RANGES = ['range_left_m', 'range_right_m', 'range_midpoint_m', 'range_left_ref_m', 'range_left_absdiff_m']
METHODS = ('M', 'B', 'A')   # motion region, detector on motion crops, detector on the full frame and tiles


# ---- inputs: cameras, telemetry, time grid ----

@dataclass
class CameraModel(Camera):
    """Pinhole camera plus what ties its video to the telemetry clock."""
    export_to_srt_s: float = 0.          # seconds to add to the export clock to get telemetry time
    frame_offset: int = 0                # frames cut from the start of the original video
    nominal_export_to_srt_s: float = None
    image_size: tuple = (1920, 1080)

    @classmethod
    def from_parameters(cls, model):
        base = Camera.from_parameters(model)
        return cls(base.K, base.R, base.t, float(model['export_to_srt_s']), int(model.get('export_frame_offset', 0)),
                   model.get('nominal_export_to_srt_s'), tuple(model.get('image_size', (1920, 1080))))

    @property
    def focal_px(self):
        return float(self.K[0, 0])

    @property
    def principal_point(self):
        return self.K[:2, 2]


def load_cameras(path):
    """Read the left and right camera from a camera_parameters.json file."""
    models = json.loads(Path(path).read_text(encoding='utf-8'))
    return {name: CameraModel.from_parameters(models[name]) for name in ('left', 'right')}


class Reference:
    """Telemetry track in local East/North/Up metres, on a regular time grid."""

    def __init__(self, grid, axes):
        self.grid = np.asarray(grid, float)
        self.axes = [np.asarray(a, float) for a in axes]

    @classmethod
    def from_srt(cls, path, grid_s=.1):
        from flight01_gps_localization import parse_telemetry
        telemetry = parse_telemetry(Path(path).read_text(encoding='utf-8-sig'), grid_s)
        return cls(telemetry['grid'], telemetry['world'].T)

    def __call__(self, times):
        return np.stack([np.interp(times, self.grid, axis) for axis in self.axes], axis=-1)

    def covers(self, t):
        return self.grid[0] <= t <= self.grid[-1]


@dataclass(frozen=True)
class Grid:
    """Export frame numbers ('ticks') of the evaluated intervals, and the evaluation step."""
    rate_hz: int = 30
    step: int = 6
    splits: tuple = (('validation', 3750, 4980), ('test', 4980, 6240))

    @classmethod
    def from_seconds(cls, rate_hz=30, step=6, validation_start_s=125., validation_end_s=166., test_end_s=208.):
        a, b, c = (int(round(s * rate_hz)) for s in (validation_start_s, validation_end_s, test_end_s))
        return cls(rate_hz, step, (('validation', a, b), ('test', b, c)))

    @property
    def first(self):
        return self.splits[0][1]

    @property
    def last(self):
        return self.splits[-1][2]

    def split_of(self, tick):
        for name, lo, hi in self.splits:
            if lo <= tick < hi:
                return name
        return None

    def same_split(self, a, b):
        return self.split_of(a) is not None and self.split_of(a) == self.split_of(b)

    def ticks(self):
        return [t for _, lo, hi in self.splits for t in range(lo, hi) if t % self.step == 0]


def right_frame_shift(cameras, grid):
    """Whole frames by which the right video lags the left one at the same telemetry time."""
    return int(round((cameras['left'].export_to_srt_s - cameras['right'].export_to_srt_s) * grid.rate_hz))


# ---- pairing and triangulation ----

def align_right(times, pixels, target, gap_limit, nearest_limit):
    """Right-camera pixel at the target time: between two detections, or the nearest one."""
    j = np.searchsorted(times, target)
    if 0 < j < len(times):
        gap = times[j] - times[j - 1]
        if 0 < gap <= gap_limit + 1e-8:
            w = (target - times[j - 1]) / gap
            return (1 - w) * pixels[j - 1] + w * pixels[j], [j - 1, j], w, 0.
    near = min(range(max(0, j - 1), min(len(times), j + 1)), key=lambda i: abs(times[i] - target), default=None)
    if near is not None and abs(times[near] - target) <= nearest_limit:
        return pixels[near], [near], 0., times[near] - target
    return None


def localize(observations, cameras, reference, grid, gap_limit=1.1, nearest_limit=.1,
             max_reprojection_px=8., min_ray_angle_deg=1.):
    """One row per export frame, misses included. Only rows with valid=True are scored.

    observations has the columns camera, tick, x, y. The left pixel of a frame
    is paired with the right pixel at the same telemetry time, taken between
    two right detections no further apart than gap_limit seconds, or from one
    detection within nearest_limit seconds.
    """
    obs = pd.DataFrame(observations, columns=['camera', 'tick', 'x', 'y']).dropna().copy()
    obs = obs[np.isfinite(obs[['x', 'y']].to_numpy(float)).all(axis=1)]
    left_cam, right_cam = cameras['left'], cameras['right']
    fl, rl, tl, dl = left_cam.focal_px, left_cam.R, left_cam.t, left_cam.export_to_srt_s
    fr, rr, tr, dr = right_cam.focal_px, right_cam.R, right_cam.t, right_cam.export_to_srt_s
    centre_l, centre_r = left_cam.principal_point, right_cam.principal_point
    cl, cr = left_cam.centre, right_cam.centre
    midpoint = (cl + cr) / 2
    rot = rr @ rl.T
    trans = tr - rot @ tl
    p1, p2 = np.eye(3, 4), np.column_stack((rot, trans))
    rows = []
    for split, lo, hi in grid.splits:
        part = obs[(obs.tick >= lo) & (obs.tick < hi)]
        left = part[part.camera == 'left'].set_index('tick')
        right = part[part.camera == 'right'].drop_duplicates('tick', keep=False).sort_values('tick')
        right_ticks = right.tick.to_numpy(int)
        times, pixels = right_ticks / float(grid.rate_hz), right[['x', 'y']].to_numpy(float)
        for tick in range(lo, hi):
            t = tick / float(grid.rate_hz) + dl
            row = dict(tick=tick, split=split, valid=False, status='missing_left_detection',
                       target_srt_time_s=t, target_right_export_time_s=t - dr)
            rows.append(row)
            if tick not in left.index:
                continue
            point = left.loc[tick]
            if point.ndim != 1:
                row['status'] = 'multiple_left_detections_ambiguous'
                continue
            u = point[['x', 'y']].to_numpy(float)
            hit = align_right(times, pixels, t - dr, gap_limit, nearest_limit)
            if hit is None:
                row['status'] = 'no_close_time_aligned_right_detection'
                continue
            v, source, weight, residual = hit
            row.update(left_x_px=u[0], left_y_px=u[1], aligned_right_x_px=v[0], aligned_right_y_px=v[1],
                       right_time_residual_s=residual,
                       right_source_frame_indices=';'.join(map(str, right_ticks[source])),
                       right_interpolation_weight=weight,
                       right_alignment_method='linear_interpolation_of_two_observed_detections'
                       if len(source) == 2 else 'nearest_detection_with_residual_time_error')
            a, b = (u - centre_l) / fl, (v - centre_r) / fr
            h = cv2.triangulatePoints(p1, p2, a[:, None], b[:, None]).ravel()
            row['status'] = 'rejected_negative_or_invalid_depth'
            if abs(h[3]) <= 1e-12:
                continue
            x = h[:3] / h[3]
            y = rot @ x + trans
            if not np.isfinite(x).all() or min(x[2], y[2]) <= 0:
                continue
            r1, r2 = np.r_[a, 1.], rot.T @ np.r_[b, 1.]
            cos = abs(r1 @ r2) / (np.linalg.norm(r1) * np.linalg.norm(r2))
            angle = np.degrees(np.arccos(np.clip(cos, 0., 1.)))
            error = max(np.linalg.norm(fl * x[:2] / x[2] + centre_l - u),
                        np.linalg.norm(fr * y[:2] / y[2] + centre_r - v))
            row.update(ray_angle_deg=angle, stereo_reprojection_max_px=error)
            if angle < min_ray_angle_deg:
                row['status'] = 'rejected_low_ray_angle'
                continue
            world = rl.T @ (x - tl)
            row.update(zip(AXES, world))
            if not reference.covers(t):
                row['status'] = 'outside_telemetry_coverage'
                continue
            label = reference(t)
            row['label_difference_3d_m'] = np.linalg.norm(world - label)
            row['valid'] = error <= max_reprojection_px
            row['status'] = ACCEPTED if row['valid'] else 'stereo_reprojection_warning'
            if row['valid']:
                row['range_left_m'] = np.linalg.norm(world - cl)
                row['range_right_m'] = np.linalg.norm(world - cr)
                row['range_midpoint_m'] = np.linalg.norm(world - midpoint)
                row['range_left_ref_m'] = np.linalg.norm(label - cl)
                row['range_left_absdiff_m'] = abs(row['range_left_m'] - row['range_left_ref_m'])
    table = pd.DataFrame(rows)
    for column in AXES + MEASURED:
        if column not in table:
            table[column] = np.nan
    table['valid'] = table['valid'].astype(bool)
    return table


def _with_rows_from(table, other, rows):
    """Copy of table in which the listed index rows come from other. Columns other lacks keep their values."""
    rows = list(rows)
    if not rows:
        return table.copy()
    patch = other.loc[rows].copy()
    for column in table.columns.difference(other.columns):
        patch[column] = table.loc[rows, column]
    keep = table.loc[~table.index.isin(rows)]
    return pd.concat([keep.astype(object), patch[table.columns].astype(object)]).sort_index().infer_objects()


def fill_short_gaps(observations, grid, max_gap_frames=12):
    """Interpolate a missing detection between two close neighbours in the same camera.

    The other camera must have a real detection at that frame, the neighbours
    must be at most max_gap_frames apart, and nothing is extrapolated or chained.
    """
    out = observations.copy().sort_values(['camera', 'tick']).reset_index(drop=True)
    out['filled'] = False
    seen = {(r.camera, int(r.tick)) for r in observations.itertuples() if np.isfinite(r.x)}
    segment = out.tick.map(lambda t: grid.split_of(int(t)) or '')
    for (camera, _), group in out.groupby(['camera', segment]):
        other = 'right' if camera == 'left' else 'left'
        present = group[group.x.notna()]
        times, pixels = present.tick.to_numpy(), present[['x', 'y']].to_numpy()
        for i in group.index[group.x.isna()]:
            t = int(out.loc[i, 'tick'])
            if (other, t) not in seen:
                continue
            j = int(np.searchsorted(times, t))
            if not 0 < j < len(times):
                continue
            a, b = times[j - 1:j + 1]
            if b - a > max_gap_frames:
                continue
            q = (t - a) / (b - a)
            out.loc[i, ['x', 'y']] = (1 - q) * pixels[j - 1] + q * pixels[j]
            out.loc[i, 'filled'] = True
    return out


def baseline_positions(anchors, tracks, cameras, reference, grid):
    """Positions on the evaluation grid from the saved detections, before any frame is decoded again.

    anchors holds one row per camera and evaluated frame (camera, tick, x, y,
    count). tracks holds short image tracks at every frame (camera, tick, x, y).
    A point comes from, in this order: a detection pair, a pair with one
    short-gap interpolation, or the image track when exactly one camera had a
    single detection.
    """
    plain = localize(anchors, cameras, reference, grid, gap_limit=.40)
    filled = localize(fill_short_gaps(anchors, grid), cameras, reference, grid, gap_limit=.40)
    gains = filled.valid & ~plain.valid
    results = _with_rows_from(plain, filled, plain.index[gains])
    results['gap_filled'] = gains.to_numpy()
    support = localize(tracks, cameras, reference, grid, gap_limit=.08, nearest_limit=.04)
    counts = anchors.pivot(index='tick', columns='camera', values='count')
    one_side = counts.index[((counts.left == 1) & (counts.right == 0)) | ((counts.right == 1) & (counts.left == 0))]
    eligible = results.tick.isin(one_side) & results.status.isin(['missing_left_detection',
                                                                  'no_close_time_aligned_right_detection'])
    fill = (eligible & support.valid).to_numpy()
    results = _with_rows_from(results, support, results.index[fill])
    results['source'] = np.select([fill, results.gap_filled.to_numpy(bool), results.valid.to_numpy(bool)],
                                  ['video_fallback', 'short_interpolation', 'aligned_stereo'], default='unavailable')
    results['time_s'] = results.tick / grid.rate_hz
    frame = results[results.tick % grid.step == 0].copy()
    for name in ('left', 'right'):
        frame[name + '_yolo_count'] = frame.tick.map(counts[name])
    frame['valid'] = frame['valid'].astype(bool)
    frame['recovery_method'] = 'none'
    return frame.set_index('tick', drop=False)


def failed_instants(base, shift, grid):
    """Evaluated frames without an accepted point whose shifted right frame lies in the same split."""
    return [int(t) for t in base.index[~base.valid.to_numpy(bool)] if grid.same_split(int(t), int(t) + shift)]


# ---- frames and candidates ----

def read_frames(path, camera, ticks, grid):
    """Decode the requested export frames of one video.

    Every frame between the first and last evaluated tick is checked to be
    present and in order, so a dropped frame cannot shift the time base.
    """
    import av
    needed, frames, expected = set(ticks), {}, grid.first
    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        stream.codec_context.thread_type = 'AUTO'
        movie.seek(int(((expected + camera.frame_offset) / grid.rate_hz - .2) / stream.time_base), stream=stream)
        for frame in movie.decode(video=0):
            tick = round(grid.rate_hz * frame.pts * stream.time_base) - camera.frame_offset
            if tick < grid.first:
                continue
            if tick >= grid.last:
                break
            if tick != expected or (frame.width, frame.height) != tuple(camera.image_size):
                raise ValueError(f'{path}: expected frame {expected} at {camera.image_size}, got {tick}')
            if tick in needed:
                frames[tick] = frame.to_ndarray(format='bgr24')
            expected += 1
        if expected != grid.last:
            raise ValueError(f'{path}: video ended at frame {expected}')
    return frames


def background_ticks(grid):
    """Frames spread over each split, used for that split's median background."""
    return {name: list(range(lo + 13, hi, 83)) for name, lo, hi in grid.splits}


def median_background(frames):
    stack = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])
    return np.partition(stack, len(stack) // 2, axis=0)[len(stack) // 2].copy()


def combine_boxes(b):
    """Class-aware NMS, then the union of boxes that still overlap."""
    b = b[(b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])]
    if not len(b):
        return b
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])

    def overlaps(i, ids):
        w = np.minimum(b[i, 2:4], b[ids, 2:4]) - np.maximum(b[i, :2], b[ids, :2])
        inter = np.maximum(w, 0).prod(axis=1)
        iou = inter / np.maximum(area[i] + area[ids] - inter, 1e-9)
        return np.where(b[i, 5] == b[ids, 5], iou, 0)

    order = np.argsort(-b[:, 4], kind='stable')
    kept = []
    while len(order):
        i, rest = order[0], order[1:]
        kept.append(i)
        order = rest[overlaps(i, rest) <= .50]
    remaining = np.asarray(kept)
    merged = []
    while len(remaining):
        group = [remaining[0]]
        remaining = remaining[1:]
        for i in group:   # the loop also visits neighbours added while it runs
            linked = overlaps(i, remaining) >= .25
            group.extend(remaining[linked])
            remaining = remaining[~linked]
        boxes = b[group]
        merged.append([*boxes[:, :2].min(axis=0), *boxes[:, 2:4].max(axis=0), boxes[:, 4].max(), boxes[0, 5]])
    return np.asarray(merged)


def motion_peaks(frame, background):
    """Up to ten compact regions that differ from the background: x, y, strength."""
    difference = cv2.absdiff(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), background)
    score = cv2.blur(np.maximum(difference.astype('float32') - 12, 0), (21, 13))   # ignore leaves and sensor noise
    peaks = []
    for _ in range(10):
        _, strength, _, (x, y) = cv2.minMaxLoc(score)
        if strength < 4:
            break
        peaks.append((x, y, strength))
        cv2.circle(score, (x, y), 72, 0, -1)
    return peaks


def motion_regions(frame, background, peaks):
    """Box of the foreground blob under each strong peak, if it has a drone-like size and shape."""
    residual = cv2.absdiff(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), background)
    out = []
    for u, v, s in peaks:
        if s < 16:
            continue
        x, y = max(u - 90, 0), max(v - 60, 0)
        cut = residual[y:v + 61, x:u + 91]
        mask = (cut > max(23, s * .55)).astype('uint8')
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        ids = labels[v - y - 5:v - y + 6, u - x - 9:u - x + 10].ravel()
        j = int(np.argmax(np.bincount(ids, minlength=n)[1:])) + 1 if n > 1 else 0
        if not j or (ids == j).sum() < 12:
            continue
        a, b, w, h, area = stats[j]
        if not (12 <= w <= 160 and 6 <= h <= 80 and 1.05 <= w / h <= 6 and area >= 75):
            continue
        if a * b == 0 or a + w >= cut.shape[1] or b + h >= cut.shape[0]:
            continue
        out.append([x + a, y + b, x + a + w, y + b + h, s, 0])
    return np.array(out, float).reshape(-1, 6)


class Detector:
    """The two low-threshold detector passes used during recovery, on one device."""

    def __init__(self, model, device):
        self.model, self.device = model, device

    def full_and_tiles(self, image):
        """Whole 1080p frame plus 640 px tiles (20% nominal overlap, last tile flush with each edge)."""
        origins = [(x, y) for y in (0, 440) for x in (0, 512, 1024, 1280)]
        tiles = [image[y:y + 640, x:x + 640].copy() for x, y in origins]
        options = dict(device=self.device, rect=True, verbose=False, save=False, conf=.05, iou=.70, max_det=300)
        whole = self.model.predict(image, imgsz=1280, **options)[0]
        parts = [whole.boxes.data.cpu().numpy()]
        for (x, y), prediction in zip(origins, self.model.predict(tiles, imgsz=960, **options), strict=True):
            b = prediction.boxes.data.cpu().numpy().copy()
            b[:, :4] += (x, y, x, y)
            b[:, :4] = np.clip(b[:, :4], 0, (1920, 1080, 1920, 1080))
            parts.append(b)
        return combine_boxes(np.concatenate(parts))

    def motion_crops(self, image, peaks):
        """Detector on a 256 px crop around each motion peak, keeping boxes centred near the peak."""
        corners = [(int(np.clip(x - 128, 0, 1664)), int(np.clip(y - 128, 0, 824))) for x, y, _ in peaks]
        if not corners:
            return np.empty((0, 6))
        crops = [image[y:y + 256, x:x + 256].copy() for x, y in corners]
        predictions = self.model.predict(crops, imgsz=640, conf=.05, iou=.70, device=self.device,
                                         verbose=False, save=False)
        hits = []
        for (x, y), (u, v, _), result in zip(corners, peaks, predictions, strict=True):
            b = result.boxes.data.cpu().numpy().copy()
            b[:, :4] += (x, y, x, y)
            centres = (b[:, :2] + b[:, 2:4]) / 2
            hits.append(b[np.linalg.norm(centres - [u, v], axis=1) <= 78])
        return combine_boxes(np.concatenate(hits))


def load_detectors(weights):
    """One detector per GPU (two at most), or one on the CPU."""
    import torch
    from ultralytics import YOLO
    count = min(2, torch.cuda.device_count())
    if not count:
        return [Detector(YOLO(str(weights)), 'cpu')]
    return [Detector(YOLO(str(weights)).to(f'cuda:{i}'), i) for i in range(count)]


def build_candidates(jobs, frames, backgrounds, detectors, grid, log=print):
    """Three candidate lists (M, A, B) for every (camera, tick) in jobs."""
    cache, start = {}, time.perf_counter()

    def work(index):
        detector = detectors[index]
        todo = jobs[index::len(detectors)]
        for done, (name, tick) in enumerate(todo, 1):
            frame, background = frames[name][tick], backgrounds[name, grid.split_of(tick)]
            peaks = motion_peaks(frame, background)
            cache[name, tick] = {'M': motion_regions(frame, background, peaks),
                                 'A': detector.full_and_tiles(frame), 'B': detector.motion_crops(frame, peaks)}
            if done % 100 == 0 or done == len(todo):
                log(f'candidates: device {index}, {done}/{len(todo)} frames, {time.perf_counter() - start:.0f} s')

    with ThreadPoolExecutor(max_workers=len(detectors)) as pool:
        list(pool.map(work, range(len(detectors))))
    return cache


# ---- matching and acceptance ----

def box_centre(b):
    return (b[:2] + b[2:4]) * .5


def fundamental_matrix(cameras):
    left, right = cameras['left'], cameras['right']
    rot = right.R @ left.R.T
    tx, ty, tz = right.t - rot @ left.t
    cross = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]])
    return np.linalg.inv(right.K).T @ cross @ rot @ np.linalg.inv(left.K)


def epipolar_distance(F, u, v):
    a, b = np.r_[u, 1.], np.r_[v, 1.]
    l, r = F.T @ b, F @ a
    return abs(b @ r) / max(1e-12, min(np.linalg.norm(l[:2]), np.linalg.norm(r[:2])))


def pair_candidates(miss, shift, candidates, method, F):
    """Best left/right pair of one candidate type at each failed instant, as observations for localize().

    Motion regions are ranked by epipolar distance and must have similar
    widths. Detector boxes must lie within 12 px of the epipolar line.
    """
    observations = []
    for t in miss:
        q = t + shift
        pairs = []
        for a in candidates['left', t][method]:
            for b in candidates['right', q][method]:
                e = epipolar_distance(F, box_centre(a), box_centre(b))
                if method == 'M':
                    if not .45 < (a[2] - a[0]) / (b[2] - b[0]) < 2.2:
                        continue
                elif e > 12:
                    continue
                pairs.append((np.sqrt(a[4] * b[4]) / (1 + (e / 8) ** 2), a, b))
        if not pairs:
            continue
        _, a, b = max(pairs, key=lambda p: p[0])
        observations.extend([['left', t, *box_centre(a)], ['right', q, *box_centre(b)]])
    return observations


def near_accepted_track(found, base, grid):
    """Recovered frames that have an accepted point of the same split within 0.4 s and 1 m + 15 m/s."""
    points = pd.concat([base.loc[base.valid], found.loc[found.valid]])
    if not points.index.is_unique:
        raise ValueError('a recovered frame already had an accepted point')
    ticks, xyz, split = points.index.to_numpy(), points[AXES].to_numpy(float), points.split.to_numpy()
    good = []
    for t, row in found[found.valid].iterrows():
        dt = np.abs(ticks - t) / float(grid.rate_hz)
        distance = np.linalg.norm(xyz - row[AXES].to_numpy(float), axis=1)
        if ((split == row.split) & (dt > 0) & (dt <= .4) & (distance <= 1 + 15 * dt)).any():
            good.append(t)
    return good


def recover(base, cameras, reference, grid, candidates, miss, shift):
    """Add recovered points to the baseline table, trying motion regions first, then the two detector passes."""
    table = base.copy()
    F = fundamental_matrix(cameras)
    for method in METHODS:
        observations = pair_candidates(miss, shift, candidates, method, F)
        found = localize(observations, cameras, reference, grid, gap_limit=0., nearest_limit=.020)
        found = found[found.tick.isin(miss)].set_index('tick', drop=False)
        rows = [t for t in near_accepted_track(found, base, grid) if not table.at[t, 'valid']]
        if not rows:
            continue
        table = _with_rows_from(table, found.drop(columns=['tick', 'split']), rows)
        table.loc[rows, 'recovery_method'] = method
        table.loc[rows, 'source'] = 'stereo_recovery_' + method
        table.loc[rows, 'gap_filled'] = False
    table['valid'] = table['valid'].astype(bool)
    table.loc[~table.valid, AXES + ['label_difference_3d_m'] + RANGES] = np.nan
    if not (table.loc[table.valid, 'stereo_reprojection_max_px'] <= 8).all() or not table.loc[base.valid, 'valid'].all():
        raise ValueError('recovery changed a point that was already accepted')
    return table


# ---- outputs ----

def candidate_rows(candidates, miss, shift):
    """Single-camera candidates of the failed instants, in the layout stereo_tracking.py reads."""
    rows = []
    for t in miss:
        for name, tick in (('left', t), ('right', t + shift)):
            for method in ('A', 'B', 'M'):
                for b in candidates.get((name, tick), {}).get(method, []):
                    if b[2] > b[0]:
                        x, y = box_centre(np.asarray(b, float))
                        rows.append(dict(frame_index=t, camera_id=name, x_px=x, y_px=y, width_px=float(b[2] - b[0]),
                                         height_px=float(b[3] - b[1]), score=float(b[4]),
                                         kind='motion' if method == 'M' else 'box', method=method))
    return rows


def size_sample_ticks(base, count):
    """Accepted detection pairs spread evenly over the measured range, for the box-size check."""
    pairs = base[base.valid & (base.source == 'aligned_stereo')].sort_values('range_left_m')
    if not len(pairs) or count <= 0:
        return []
    pick = np.unique(np.linspace(0, len(pairs) - 1, min(count, len(pairs))).round().astype(int))
    return sorted(int(t) for t in pairs.tick.to_numpy()[pick])


def box_size_rows(ticks, table, frames, detector, shift, max_miss_px=40.):
    """Detector box at the accepted pixel of each sampled frame, with the stereo range of that camera."""
    rows = []
    for t in ticks:
        r = table.loc[t]
        for name, tick, pixel, distance in (('left', t, (r.left_x_px, r.left_y_px), r.range_left_m),
                                            ('right', t + shift, (r.aligned_right_x_px, r.aligned_right_y_px),
                                             r.range_right_m)):
            if tick not in frames[name]:
                continue
            boxes = detector.full_and_tiles(frames[name][tick])
            if not len(boxes):
                continue
            centres = (boxes[:, :2] + boxes[:, 2:4]) / 2
            miss = np.linalg.norm(centres - np.array(pixel, float), axis=1)
            j = int(miss.argmin())
            if miss[j] > max_miss_px:
                continue
            rows.append(dict(frame_index=t, camera_id=name, time_s=float(r.time_s), range_m=float(distance),
                             width_px=float(boxes[j, 2] - boxes[j, 0]), height_px=float(boxes[j, 3] - boxes[j, 1]),
                             confidence=float(boxes[j, 4]), centre_miss_px=float(miss[j])))
    return rows


def left_box_widths(table, anchors, max_miss_px=8.):
    """Width of the left detector box at each accepted frame, when the saved detections carry a width column."""
    widths = pd.Series(np.nan, index=table.index)
    if 'w' not in anchors:
        return widths
    left = anchors[(anchors.camera == 'left') & anchors.tick.isin(table.index)]
    for t, group in left.groupby('tick'):
        r = table.loc[t]
        if not r.valid:
            continue
        miss = np.hypot(group.x - r.left_x_px, group.y - r.left_y_px)
        if miss.min() <= max_miss_px:
            widths[t] = float(group.w.iloc[int(np.nanargmin(miss.to_numpy()))])
    return widths


def export_table(table, grid, anchors=None):
    """The table as it is written to positions_5hz.csv, with the columns the other scripts read."""
    out = table.copy()
    if anchors is not None:
        out['left_box_width_px'] = left_box_widths(out, anchors)
    out.insert(0, 'left_elapsed_time_s', out.tick / grid.rate_hz)
    out.insert(0, 'frame_index', out.tick)
    return out.reset_index(drop=True)


def summarise(table, grid):
    """Coverage and difference from telemetry on the evaluation grid, per split."""
    out = {}
    for name, _, _ in grid.splits:
        part = table[table.split == name]
        hit = part[part.valid]
        d = hit.label_difference_3d_m
        out[name] = dict(instants=int(len(part)), accepted=int(len(hit)),
                         coverage_pct=100 * len(hit) / max(len(part), 1),
                         median_difference_m=float(d.median()), p90_difference_m=float(d.quantile(.9)),
                         rmse_difference_m=float(np.sqrt((d ** 2).mean())),
                         median_reprojection_px=float(hit.stereo_reprojection_max_px.median()),
                         left_range_mean_abs_difference_m=float(hit.range_left_absdiff_m.mean()),
                         left_range_median_m=float(hit.range_left_m.median()),
                         sources={str(k): int(v) for k, v in hit.source.value_counts().items()})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--camera-parameters', required=True, help='camera_parameters.json (kept outside the repository)')
    parser.add_argument('--srt-path', required=True, help='DJI telemetry .SRT')
    parser.add_argument('--anchors-csv', required=True, help='per-frame detections: camera, tick, x, y, count')
    parser.add_argument('--tracks-csv', required=True, help='image tracks at every frame: camera, tick, x, y')
    parser.add_argument('--left-video')
    parser.add_argument('--right-video')
    parser.add_argument('--weights', help='detector checkpoint (.pt)')
    parser.add_argument('--skip-recovery', action='store_true',
                        help='stop after the saved detections: no video, no detector')
    parser.add_argument('--validation-start-s', type=float, default=125.)
    parser.add_argument('--validation-end-s', type=float, default=166.)
    parser.add_argument('--test-end-s', type=float, default=208.)
    parser.add_argument('--box-size-sample', type=int, default=72,
                        help='accepted frames on which to measure the detector box (0 to skip)')
    parser.add_argument('--output-dir', default='outputs/recovery')
    args = parser.parse_args()

    cameras = load_cameras(args.camera_parameters)
    reference = Reference.from_srt(args.srt_path)
    grid = Grid.from_seconds(30, 6, args.validation_start_s, args.validation_end_s, args.test_end_s)
    anchors, tracks = pd.read_csv(args.anchors_csv), pd.read_csv(args.tracks_csv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    table = baseline_positions(anchors, tracks, cameras, reference, grid)
    summary = dict(before_recovery=summarise(table, grid))
    if not args.skip_recovery:
        if not (args.left_video and args.right_video and args.weights):
            parser.error('recovery needs --left-video, --right-video and --weights (or pass --skip-recovery)')
        shift = right_frame_shift(cameras, grid)
        miss = failed_instants(table, shift, grid)
        sample = size_sample_ticks(table, args.box_size_sample)
        needed = {'left': set(miss) | set(sample),
                  'right': {t + shift for t in miss} | {t + shift for t in sample if grid.same_split(t, t + shift)}}
        scene = background_ticks(grid)
        frames, backgrounds = {}, {}
        for name, path in (('left', args.left_video), ('right', args.right_video)):
            wanted = needed[name] | {t for ticks in scene.values() for t in ticks}
            frames[name] = read_frames(path, cameras[name], wanted, grid)
            for split, ticks in scene.items():
                backgrounds[name, split] = median_background([frames[name][t] for t in ticks])
            print(f'{name}: decoded {len(frames[name])} frames', flush=True)
        detectors = load_detectors(args.weights)
        jobs = sorted({(name, tick) for t in miss for name, tick in (('left', t), ('right', t + shift))})
        candidates = build_candidates(jobs, frames, backgrounds, detectors, grid)
        table = recover(table, cameras, reference, grid, candidates, miss, shift)
        pd.DataFrame(candidate_rows(candidates, miss, shift)).to_csv(out / 'candidates.csv', index=False)
        sizes = box_size_rows(sample, table, frames, detectors[0], shift)
        if sizes:
            pd.DataFrame(sizes).to_csv(out / 'box_sizes.csv', index=False)
        summary.update(right_frame_shift=shift, failed_instants_decoded=len(miss), after_recovery=summarise(table, grid))

    export_table(table, grid, anchors).to_csv(out / 'positions_5hz.csv', index=False)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
