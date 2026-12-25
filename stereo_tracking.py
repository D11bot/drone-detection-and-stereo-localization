"""3D tracking filter with a single-view fallback for a calibrated two-camera rig.

I use this after stereo localization to fill the instants where triangulation
failed. A constant-velocity Kalman filter runs over the accepted stereo points.
At a failed instant it either picks the left/right candidate pair that agrees
with its prediction, or updates from one camera alone: the pixel gives the
direction, and the width of a detection box gives a rough range. A backward
smoothing pass gives the offline result. The position reference (telemetry) is
never used inside the loop.
"""
from dataclasses import dataclass, field
from pathlib import Path
import argparse
import csv
import json

import numpy as np


@dataclass
class Camera:
    """Pinhole camera with a world-to-camera pose."""
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray

    @classmethod
    def from_parameters(cls, model):
        """Build a camera from one entry of camera_parameters.json."""
        return cls(np.asarray(model['K'], float),
                   np.asarray(model['R_world_to_camera'], float),
                   np.asarray(model['t_world_to_camera'], float).reshape(3))

    @property
    def centre(self):
        return -self.R.T @ self.t

    def project(self, point):
        uvw = self.K @ (self.R @ np.asarray(point, float) + self.t)
        return uvw[:2] / uvw[2]

    def jacobian(self, point, step=1e-3):
        """Change of the pixel with the 3D point, by central differences."""
        point = np.asarray(point, float)
        return np.column_stack([(self.project(point + step * e) - self.project(point - step * e)) / (2 * step)
                                for e in np.eye(3)])

    def ray(self, pixel):
        direction = self.R.T @ np.linalg.solve(self.K, np.r_[np.asarray(pixel, float), 1.])
        return direction / np.linalg.norm(direction)

    def distance(self, point):
        return float(np.linalg.norm(np.asarray(point, float) - self.centre))


def triangulate(left, right, left_pixel, right_pixel):
    """Midpoint of the two rays, with the checks used to accept a stereo point.

    Returns the point, the larger reprojection error in pixels, the angle
    between the rays in degrees, and the smaller distance along the two rays
    (negative when the point lies behind a camera).
    """
    d1, d2 = left.ray(left_pixel), right.ray(right_pixel)
    c1, c2 = left.centre, right.centre
    along = np.linalg.lstsq(np.column_stack([d1, -d2]), c2 - c1, rcond=None)[0]
    point = (c1 + along[0] * d1 + c2 + along[1] * d2) / 2
    error = max(np.linalg.norm(left.project(point) - left_pixel),
                np.linalg.norm(right.project(point) - right_pixel))
    angle = np.degrees(np.arccos(np.clip(abs(d1 @ d2), 0., 1.)))
    return point, float(error), float(angle), float(along.min())


@dataclass
class TrackingConfig:
    acceleration_noise: float = 4.0       # m/s^2, how hard the target may manoeuvre
    stereo_sd_m: float = 0.05             # noise of an accepted stereo point
    box_pixel_sd: float = 4.0             # centre of a detector box
    motion_pixel_sd: float = 8.0          # centre of a motion region
    range_relative_sd: float = 0.15       # range from box width, as a fraction of the range
    object_width_m: dict = field(default_factory=dict)   # per camera; empty disables range from size
    pixel_gate: float = 13.8              # squared Mahalanobis limit for a single pixel (2 degrees of freedom)
    pixel_gate_px: float = 200.0
    pair_gate: float = 16.3               # squared Mahalanobis limit for a triangulated pair (3 degrees of freedom)
    max_reprojection_px: float = 8.0
    min_ray_angle_deg: float = 1.0
    max_pairs_per_camera: int = 6


@dataclass
class Candidate:
    """One single-camera observation: pixel centre, box width, and whether the width can be trusted."""
    pixel: np.ndarray
    width_px: float = 0.0
    kind: str = 'box'                     # 'box' (detector) or 'motion' (background subtraction)


@dataclass
class Instant:
    """What is known at one time: an accepted stereo point, or per-camera candidates."""
    time_s: float
    stereo: np.ndarray = None
    candidates: dict = field(default_factory=lambda: {'left': [], 'right': []})


class ConstantVelocityTrack:
    """Kalman filter with state [position, velocity] and white acceleration noise."""

    def __init__(self, position, cfg):
        self.x = np.r_[np.asarray(position, float), 0., 0., 0.]
        self.P = np.diag([cfg.stereo_sd_m ** 2] * 3 + [9.] * 3)
        self.cfg = cfg

    def predict(self, dt):
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)
        eye = np.eye(3)
        Q = np.block([[dt ** 4 / 4 * eye, dt ** 3 / 2 * eye],
                      [dt ** 3 / 2 * eye, dt ** 2 * eye]]) * self.cfg.acceleration_noise ** 2
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return F

    def _update(self, innovation, H, R):
        S = H @ self.P @ H.T + R
        gain = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + gain @ innovation
        self.P = (np.eye(6) - gain @ H) @ self.P
        self.P = (self.P + self.P.T) / 2
        return innovation, S

    def update_position(self, point, sd):
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        return self._update(np.asarray(point, float) - self.x[:3], H, sd ** 2 * np.eye(3))

    def update_pixel(self, camera, pixel, sd):
        H = np.hstack([camera.jacobian(self.x[:3]), np.zeros((2, 3))])
        return self._update(np.asarray(pixel, float) - camera.project(self.x[:3]), H, sd ** 2 * np.eye(2))

    def update_range(self, camera, distance, sd):
        offset = self.x[:3] - camera.centre
        norm = np.linalg.norm(offset)
        H = np.hstack([offset[None] / norm, np.zeros((1, 3))])
        return self._update(np.array([distance - norm]), H, np.array([[sd ** 2]]))

    def pixel_distance(self, camera, pixel, sd):
        """Squared Mahalanobis distance and plain pixel distance of a candidate from the prediction."""
        H = camera.jacobian(self.x[:3])
        S = H @ self.P[:3, :3] @ H.T + sd ** 2 * np.eye(2)
        innovation = np.asarray(pixel, float) - camera.project(self.x[:3])
        return float(innovation @ np.linalg.solve(S, innovation)), float(np.linalg.norm(innovation))


def worst_direction_sd(covariance):
    """One-sigma uncertainty along the worst direction of the position."""
    return float(np.sqrt(np.linalg.eigvalsh(covariance[:3, :3]).max()))


def _pixel_sd(candidate, cfg):
    return cfg.box_pixel_sd if candidate.kind == 'box' else cfg.motion_pixel_sd


def _fill_failed_instant(track, instant, cameras, cfg):
    """Use the candidates of a failed instant. Returns the source label and a fixed stereo point, if any."""
    gated = {}
    for name, camera in cameras.items():
        scored = []
        for candidate in instant.candidates.get(name, []):
            d2, pixels = track.pixel_distance(camera, candidate.pixel, _pixel_sd(candidate, cfg))
            if d2 <= cfg.pixel_gate and pixels <= cfg.pixel_gate_px:
                scored.append((d2, candidate))
        gated[name] = [c for _, c in sorted(scored, key=lambda item: item[0])]
    best = None
    for a in gated.get('left', [])[:cfg.max_pairs_per_camera]:
        for b in gated.get('right', [])[:cfg.max_pairs_per_camera]:
            point, error, angle, depth = triangulate(cameras['left'], cameras['right'], a.pixel, b.pixel)
            if depth <= 0 or angle < cfg.min_ray_angle_deg or error > cfg.max_reprojection_px:
                continue
            offset = point - track.x[:3]
            spread = track.P[:3, :3] + cfg.stereo_sd_m ** 2 * np.eye(3)
            if offset @ np.linalg.solve(spread, offset) <= cfg.pair_gate and (best is None or error < best[0]):
                best = (error, point)
    if best is not None:
        track.update_position(best[1], cfg.stereo_sd_m)
        return 'stereo_by_prediction', best[1]
    used = []
    for name, camera in cameras.items():
        if not gated[name]:
            continue
        candidate = gated[name][0]
        track.update_pixel(camera, candidate.pixel, _pixel_sd(candidate, cfg))
        used.append(name)
        width = cfg.object_width_m.get(name)
        if candidate.kind == 'box' and width and candidate.width_px > 3:
            distance = camera.K[0, 0] * width / candidate.width_px
            track.update_range(camera, distance, cfg.range_relative_sd * distance)
    if not used:
        return 'prediction_only', None
    return ('single_view_' + used[0]) if len(used) == 1 else 'both_views_unpaired', None


def run_track(instants, cameras, cfg):
    """Forward filter over a time-ordered sequence, then a backward smoothing pass.

    Each returned row holds the causal estimate (position, sd), the smoothed
    estimate (position_smoothed, sd_smoothed), the source label, and the
    one-step prediction score of accepted stereo points (nll), which is what
    tune() minimises.
    """
    track, rows, history, previous = None, [], [], None
    for instant in instants:
        row = dict(time_s=instant.time_s, source='none', position=None, sd=np.nan, nll=np.nan)
        if track is None:
            if instant.stereo is not None:
                track = ConstantVelocityTrack(instant.stereo, cfg)
                previous = instant.time_s
                row.update(source='stereo', position=track.x[:3].copy(), sd=cfg.stereo_sd_m)
                history.append((track.x.copy(), track.P.copy(), track.x.copy(), track.P.copy(), np.eye(6)))
            else:
                history.append(None)
            rows.append(row)
            continue
        F = track.predict(instant.time_s - previous)
        previous = instant.time_s
        predicted = (track.x.copy(), track.P.copy())
        if instant.stereo is not None:
            innovation, S = track.update_position(instant.stereo, cfg.stereo_sd_m)
            row.update(source='stereo', nll=float(.5 * (innovation @ np.linalg.solve(S, innovation)
                                                         + np.log(np.linalg.det(S)))))
        else:
            row['source'], fixed = _fill_failed_instant(track, instant, cameras, cfg)
            if fixed is not None:
                row['fixed_position'] = fixed
        row.update(position=track.x[:3].copy(), sd=worst_direction_sd(track.P))
        rows.append(row)
        history.append((*predicted, track.x.copy(), track.P.copy(), F))
    live = [i for i, item in enumerate(history) if item is not None]
    smoothed = {live[-1]: history[live[-1]][2:4]} if live else {}
    for earlier, later in zip(live[-2::-1], live[:0:-1]):
        x_pred, P_pred, _, _, F = history[later]
        _, _, x_filt, P_filt, _ = history[earlier]
        gain = P_filt @ F.T @ np.linalg.inv(P_pred)
        x_s, P_s = smoothed[later]
        smoothed[earlier] = (x_filt + gain @ (x_s - x_pred), P_filt + gain @ (P_s - P_pred) @ gain.T)
    for index, row in enumerate(rows):
        if index in smoothed:
            row['position_smoothed'] = smoothed[index][0][:3].copy()
            row['sd_smoothed'] = worst_direction_sd(smoothed[index][1])
        else:
            row['position_smoothed'], row['sd_smoothed'] = None, np.nan
    return rows


def tune(instants, cameras, cfg, acceleration_grid=(.25, .5, 1., 2., 4., 8.), stereo_sd_grid=(.05, .1, .2, .3, .5)):
    """Pick the two filter numbers that best predict each accepted stereo point one step ahead.

    Run this on a validation stretch only, then keep the values fixed.
    """
    best = None
    for acceleration in acceleration_grid:
        for stereo_sd in stereo_sd_grid:
            trial = TrackingConfig(**{**cfg.__dict__, 'acceleration_noise': acceleration, 'stereo_sd_m': stereo_sd})
            score = np.nanmean([row['nll'] for row in run_track(instants, cameras, trial)])
            if best is None or score < best[0]:
                best = (score, trial)
    return best[1]


def dropout_test(instants, pixels, cameras, cfg, gap_steps=(5, 15, 30), stride=25, margin=10):
    """Hide one camera where stereo worked and compare the fallback with the stereo answer.

    pixels[i] holds the left and right pixel (and optional left box width) of
    instant i. No position reference is involved: the error is the distance
    between the fallback position and the stereo position it replaces.
    """
    valid = np.array([item.stereo is not None for item in instants])
    results = []
    for gap in gap_steps:
        for start in range(margin, len(instants) - gap - 1, stride):
            if not valid[start - margin:start + gap + 1].all():
                continue
            hidden = range(start, start + gap)
            for seen_by, use_size in (('left', False), ('left', True), ('right', False)):
                trial = list(instants)
                for i in hidden:
                    pixel = pixels[i]['left' if seen_by == 'left' else 'right']
                    width = pixels[i].get('left_width_px', 0.) if (seen_by == 'left' and use_size) else 0.
                    candidate = Candidate(np.asarray(pixel, float), width, 'box' if width else 'motion')
                    trial[i] = Instant(instants[i].time_s, None, {seen_by: [candidate]})
                rows = run_track(trial, cameras, cfg)
                for i in hidden:
                    truth = instants[i].stereo
                    results.append(dict(gap_s=instants[start + gap - 1].time_s - instants[start - 1].time_s,
                                        seen_by=seen_by, size_used=use_size,
                                        into_gap_s=instants[i].time_s - instants[start - 1].time_s,
                                        error_causal_m=float(np.linalg.norm(rows[i]['position'] - truth)),
                                        sd_causal_m=rows[i]['sd'],
                                        error_offline_m=float(np.linalg.norm(rows[i]['position_smoothed'] - truth)),
                                        sd_offline_m=rows[i]['sd_smoothed']))
    return results


# ---- command line: run on the outputs of flight01_gps_localization.py ----

ACCEPTED = 'gps_calibrated_exploratory'
AXES = ('estimate_east_m', 'estimate_north_m', 'estimate_dji_relative_height_m')


def _number(row, key):
    value = row.get(key, '')
    return float(value) if value not in ('', None) else np.nan


def load_instants(localization_csv, candidates_csv=None):
    """Read gps_localization.csv or positions_5hz.csv, and optional per-camera candidates for the failed instants.

    The candidate file needs the columns frame_index, camera_id, x_px, y_px,
    and optionally width_px and kind ('box' or 'motion'). A left_box_width_px
    column in the positions, if present, lets the dropout test use the box size.
    """
    with open(localization_csv, newline='', encoding='utf-8-sig') as stream:
        table = sorted(csv.DictReader(stream), key=lambda r: float(r['left_elapsed_time_s']))
    extra = {}
    if candidates_csv:
        with open(candidates_csv, newline='', encoding='utf-8-sig') as stream:
            for r in csv.DictReader(stream):
                candidate = Candidate(np.array([float(r['x_px']), float(r['y_px'])]),
                                      float(r.get('width_px') or 0.), r.get('kind') or 'box')
                extra.setdefault((int(r['frame_index']), r['camera_id']), []).append(candidate)
    instants, pixels, meta = [], [], []
    for r in table:
        frame = int(r['frame_index'])
        point = np.array([_number(r, k) for k in AXES])
        accepted = r.get('status') == ACCEPTED and np.isfinite(point).all()
        candidates = {name: extra.get((frame, name), []) for name in ('left', 'right')}
        instants.append(Instant(float(r['left_elapsed_time_s']), point if accepted else None, candidates))
        width = _number(r, 'left_box_width_px')
        pixels.append(dict(left=(_number(r, 'left_x_px'), _number(r, 'left_y_px')),
                           right=(_number(r, 'aligned_right_x_px'), _number(r, 'aligned_right_y_px')),
                           left_width_px=width if np.isfinite(width) else 0.))
        meta.append(dict(frame_index=frame, split=r.get('split', ''), status=r.get('status', '')))
    return instants, pixels, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--localization-csv', required=True,
                        help='gps_localization.csv from the localization run, or positions_5hz.csv from stereo_recovery.py')
    parser.add_argument('--camera-parameters', required=True, help='camera_parameters.json from the same run')
    parser.add_argument('--candidates-csv', help='optional single-camera candidates for the failed instants')
    parser.add_argument('--object-width-m', type=float, nargs='+',
                        help='box width of the drone in metres (one value, or left then right); enables range from size')
    parser.add_argument('--tune-split', default='validation', help='split used to tune the filter')
    parser.add_argument('--output-dir', default='outputs/tracking')
    args = parser.parse_args()

    models = json.loads(Path(args.camera_parameters).read_text(encoding='utf-8'))
    cameras = {name: Camera.from_parameters(models[name]) for name in ('left', 'right')}
    instants, pixels, meta = load_instants(args.localization_csv, args.candidates_csv)
    cfg = TrackingConfig()
    if args.object_width_m:
        cfg.object_width_m = {'left': args.object_width_m[0], 'right': args.object_width_m[-1]}
    splits = sorted({m['split'] for m in meta})
    index = {s: [i for i, m in enumerate(meta) if m['split'] == s] for s in splits}
    tuning = [instants[i] for i in index.get(args.tune_split, [])]
    if sum(item.stereo is not None for item in tuning) >= 10:
        cfg = tune(tuning, cameras, cfg)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tracked, dropout, summary = [], [], dict(acceleration_noise=cfg.acceleration_noise, stereo_sd_m=cfg.stereo_sd_m, splits={})
    for split in splits:
        if split in ('calibration', 'buffer'):
            continue                       # the tracker is evaluated only where the camera models are held fixed
        ids = index[split]
        rows = run_track([instants[i] for i in ids], cameras, cfg)
        before = sum(instants[i].stereo is not None for i in ids)
        added = {'causal': 0, 'offline': 0}
        for i, row in zip(ids, rows):
            causal = row.get('fixed_position', row['position'])
            offline = row.get('fixed_position', row['position_smoothed'])
            fixed = 'fixed_position' in row
            sd_c, sd_o = (cfg.stereo_sd_m, cfg.stereo_sd_m) if fixed else (row['sd'], row['sd_smoothed'])
            if row['source'] not in ('none', 'stereo', 'prediction_only'):
                added['causal'] += sd_c <= 1.
                added['offline'] += sd_o <= 1.
            line = dict(frame_index=meta[i]['frame_index'], split=split, time_s=row['time_s'], source=row['source'],
                        sd_causal_m=sd_c, sd_offline_m=sd_o)
            for label, value in (('causal', causal), ('offline', offline)):
                for axis, name in enumerate(('east_m', 'north_m', 'height_m')):
                    line[f'{label}_{name}'] = '' if value is None else float(value[axis])
            tracked.append(line)
        summary['splits'][split] = dict(instants=len(ids), stereo=before,
                                        added_observed_within_1m_causal=int(added['causal']),
                                        added_observed_within_1m_offline=int(added['offline']),
                                        coverage_before_pct=100 * before / len(ids),
                                        coverage_causal_pct=100 * (before + added['causal']) / len(ids),
                                        coverage_offline_pct=100 * (before + added['offline']) / len(ids))
        for result in dropout_test([instants[i] for i in ids], [pixels[i] for i in ids], cameras, cfg):
            dropout.append(dict(split=split, **result))
    for name, table in (('tracking.csv', tracked), ('dropout_test.csv', dropout)):
        if table:
            with open(out / name, 'w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
    (out / 'tracking_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
