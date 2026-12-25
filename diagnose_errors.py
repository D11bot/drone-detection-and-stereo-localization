"""Where does the difference between the stereo positions and telemetry come from?

Four checks, each written as a small table:

  offsets      the difference split into a constant offset and scatter, per interval
  angles       whether the offset behaves like a fixed distance or like a fixed
               angle, and which correction of the pixel residuals removes it
  box size     detector box width times stereo range: a scale check that needs
               no position reference
  separation   calibration residual when the distance between the two cameras
               is forced to a given length

The accepted pixel pairs are triangulated again with the cameras passed in, so
the same checks can be repeated under another camera model. Only differences
are written, never telemetry coordinates.
"""
from pathlib import Path
import argparse
import json

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from stereo_recovery import ACCEPTED, CameraModel, Reference, load_cameras

SPLITS = ('calibration', 'validation', 'test')


def project(camera, world):
    """Pixels of world points (n x 3). Points behind the camera are pushed far out of the image."""
    xyz = np.asarray(world, float) @ camera.R.T + camera.t
    return camera.principal_point + camera.focal_px * xyz[:, :2] / np.maximum(xyz[:, 2:], .001), xyz[:, 2]


def triangulate_pairs(cameras, left_pixels, right_pixels):
    """World points of pixel pairs, with the checks used to accept a stereo point."""
    left, right = cameras['left'], cameras['right']
    rel = right.R @ left.R.T
    shift = right.t - rel @ left.t
    a = (np.asarray(left_pixels, float) - left.principal_point) / left.focal_px
    b = (np.asarray(right_pixels, float) - right.principal_point) / right.focal_px
    h = cv2.triangulatePoints(np.eye(3, 4), np.column_stack((rel, shift)), a.T.copy(), b.T.copy())
    x = (h[:3] / h[3]).T
    world = (x - left.t) @ left.R
    y = world @ right.R.T + right.t
    error = np.maximum(np.linalg.norm(left.focal_px * x[:, :2] / x[:, 2:] + left.principal_point - left_pixels, axis=1),
                       np.linalg.norm(right.focal_px * y[:, :2] / y[:, 2:] + right.principal_point - right_pixels, axis=1))
    r1 = np.column_stack((a, np.ones(len(a))))
    r2 = np.column_stack((b, np.ones(len(b)))) @ rel
    cos = np.abs((r1 * r2).sum(axis=1)) / (np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1))
    return world, error, np.degrees(np.arccos(cos.clip(0, 1))), np.minimum(x[:, 2], y[:, 2])


def load_reviewed_pairs(path):
    """Hand-checked calibration pairs: export time, left x/y, right x/y."""
    table = pd.read_csv(path)
    return table[['export_time_s', 'left_x_px', 'left_y_px', 'right_x_px', 'right_y_px']].to_numpy(float)


def collect_points(positions, cameras, reference, reviewed=None):
    """One row per accepted pixel pair (and per reviewed calibration pair): differences only.

    Evaluated pairs are timed by the left frame, to which the right pixel was
    aligned. In a reviewed pair each pixel keeps its own camera clock, and the
    3D point is compared with telemetry at the time between the two.
    """
    left, right = cameras['left'], cameras['right']
    ok = positions[positions.status == ACCEPTED]
    ok = ok[np.isfinite(ok[['left_x_px', 'left_y_px', 'aligned_right_x_px', 'aligned_right_y_px']].to_numpy(float)).all(axis=1)]
    export = ok.left_elapsed_time_s.to_numpy(float)
    blocks = [dict(split=ok.split.to_numpy(), source=ok.source.to_numpy() if 'source' in ok else np.full(len(ok), ''),
                   frame_index=ok.frame_index.to_numpy(), export_time_s=export,
                   t_left=export + left.export_to_srt_s, t_right=export + left.export_to_srt_s,
                   pixels=ok[['left_x_px', 'left_y_px', 'aligned_right_x_px', 'aligned_right_y_px']].to_numpy(float))]
    if reviewed is not None and len(reviewed):
        t = reviewed[:, 0]
        blocks.insert(0, dict(split=np.full(len(t), 'calibration'), source=np.full(len(t), 'reviewed_pair'),
                              frame_index=np.full(len(t), -1), export_time_s=t, t_left=t + left.export_to_srt_s,
                              t_right=t + right.export_to_srt_s, pixels=reviewed[:, 1:5]))
    merged = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
    pixels = merged.pop('pixels')
    world, error, angle, depth = triangulate_pairs(cameras, pixels[:, :2], pixels[:, 2:])
    label = reference((merged['t_left'] + merged['t_right']) / 2)
    e = world - label
    d = label - left.centre                               # reference seen from the left camera
    seen = d + e
    points = pd.DataFrame(merged)
    points[['x_left', 'y_left', 'x_right', 'y_right']] = pixels
    points[['e_east', 'e_north', 'e_up']] = e
    points['e_norm'] = np.linalg.norm(e, axis=1)
    points['range_ref'] = np.linalg.norm(d, axis=1)
    points['range_ref_right'] = np.linalg.norm(label - right.centre, axis=1)
    points['range_stereo'] = np.linalg.norm(seen, axis=1)
    points['range_stereo_right'] = np.linalg.norm(world - right.centre, axis=1)
    points['e_range'] = points.range_stereo - points.range_ref
    points['distance_h'] = np.hypot(d[:, 0], d[:, 1])
    points['d_elevation_deg'] = np.degrees(np.arctan2(seen[:, 2], np.hypot(seen[:, 0], seen[:, 1]))
                                           - np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    azimuth = np.degrees(np.arctan2(seen[:, 0], seen[:, 1]) - np.arctan2(d[:, 0], d[:, 1]))
    points['d_azimuth_deg'] = (azimuth + 180) % 360 - 180
    points['range_ratio_pct'] = 100 * points.e_range / points.range_ref
    points['reprojection_px'], points['ray_angle_deg'], points['depth_ok'] = error, angle, depth > 0
    residual = np.column_stack([project(left, reference(merged['t_left']))[0] - pixels[:, :2],
                                project(right, reference(merged['t_right']))[0] - pixels[:, 2:]])
    points[['rx_left', 'ry_left', 'rx_right', 'ry_right']] = residual   # telemetry projection minus observed pixel
    return points


def offset_table(points):
    """Constant offset and scatter of the difference from telemetry, per interval."""
    groups = [(name, points[points.split == name]) for name in SPLITS]
    for name in SPLITS[1:]:
        part = points[points.split == name]
        groups += [(f'{name}|{source}', part[part.source == source]) for source in sorted(set(part.source)) if source]
    rows = []
    for name, g in groups:
        if len(g) < 2:
            continue
        E = g[['e_east', 'e_north', 'e_up']].to_numpy(float)
        m = E.mean(axis=0)
        rows.append(dict(group=name, n=len(g), mean_east_m=m[0], mean_north_m=m[1], mean_up_m=m[2],
                         sd_east_m=E.std(axis=0)[0], sd_north_m=E.std(axis=0)[1], sd_up_m=E.std(axis=0)[2],
                         offset_m=np.linalg.norm(m), median_difference_m=g.e_norm.median(),
                         p90_difference_m=g.e_norm.quantile(.9), rms_m=np.sqrt((E ** 2).sum(axis=1).mean()),
                         offset_share=float(m @ m / (E ** 2).sum(axis=1).mean()),
                         scatter_after_offset_m=np.sqrt(((E - m) ** 2).sum(axis=1).mean()),
                         range_error_mean_m=g.e_range.mean(), range_error_median_abs_m=g.e_range.abs().median(),
                         median_range_m=g.range_ref.median(), median_reprojection_px=g.reprojection_px.median(),
                         p90_reprojection_px=g.reprojection_px.quantile(.9)))
    return pd.DataFrame(rows)


def angle_table(points):
    """Is the height offset a fixed distance, or does it grow with distance like a fixed angle?"""
    rows = []
    for name in SPLITS:
        g = points[points.split == name]
        if len(g) < 3:
            continue
        up, distance = g.e_up.to_numpy(float), g.distance_h.to_numpy(float)
        slope = float(distance @ up / (distance @ distance))
        both = np.linalg.lstsq(np.column_stack([np.ones(len(g)), distance]), up, rcond=None)[0]
        rms = lambda r: float(np.sqrt(np.mean(r ** 2)))
        rows.append(dict(split=name, n=len(g), elevation_offset_deg=g.d_elevation_deg.mean(),
                         elevation_sd_deg=g.d_elevation_deg.std(), azimuth_offset_deg=g.d_azimuth_deg.mean(),
                         azimuth_sd_deg=g.d_azimuth_deg.std(), range_offset_pct=g.range_ratio_pct.mean(),
                         range_sd_pct=g.range_ratio_pct.std(), up_rms_m=rms(up),
                         up_rms_after_constant_m=rms(up - up.mean()), up_per_m_of_distance=slope,
                         up_rms_after_proportional_m=rms(up - slope * distance),
                         up_rms_after_both_m=rms(up - both[0] - both[1] * distance),
                         vertical_pixel_residual_left=g.ry_left.mean(), vertical_pixel_residual_right=g.ry_right.mean(),
                         horizontal_pixel_residual_left=g.rx_left.mean(), horizontal_pixel_residual_right=g.rx_right.mean()))
    return pd.DataFrame(rows)


def pixel_correction_table(points, cameras, reference):
    """Pixel residual after each kind of correction, fitted and scored per interval.

    A telemetry track that sits a fixed distance from the drone gives pixel
    residuals that shrink with range. A fault in the camera model, or an
    angular error, gives residuals of about the same size at every range.
    """
    left, right = cameras['left'], cameras['right']
    rms = lambda r: float(np.sqrt(np.mean(r ** 2)))
    rows = []
    for name in SPLITS:
        g = points[points.split == name]
        if len(g) < 8:
            continue
        t_left, t_right = g.t_left.to_numpy(float), g.t_right.to_numpy(float)
        seen = g[['x_left', 'y_left', 'x_right', 'y_right']].to_numpy(float)

        def residual(shift=0., clock=0.):
            return np.column_stack([project(left, reference(t_left + clock) + shift)[0] - seen[:, :2],
                                    project(right, reference(t_right + clock) + shift)[0] - seen[:, 2:]])

        plain = residual()
        track = least_squares(lambda x: residual(x[None, :]).ravel(), np.zeros(3), loss='soft_l1', f_scale=8.).x
        clock = float(least_squares(lambda x: residual(0., x[0]).ravel(), np.zeros(1), loss='soft_l1', f_scale=8.).x[0])
        pixel = np.median(plain, axis=0)
        with_focal = []
        for camera, times, k in ((left, t_left, 0), (right, t_right, 2)):
            centred = project(camera, reference(times))[0] - camera.principal_point
            design = np.zeros((2 * len(g), 3))
            design[0::2, 0] = 1
            design[1::2, 1] = 1
            design[:, 2] = centred.ravel()
            fit = np.linalg.lstsq(design, plain[:, k:k + 2].ravel(), rcond=None)[0]
            with_focal.append(plain[:, k:k + 2] - fit[:2] - fit[2] * centred)
        rows.append(dict(split=name, n=len(g), range_p10_m=g.range_ref.quantile(.1), range_p90_m=g.range_ref.quantile(.9),
                         rms_none_px=rms(plain), rms_track_shift_px=rms(residual(track[None, :])),
                         rms_pixel_shift_px=rms(plain - pixel), rms_pixel_shift_and_focal_px=rms(np.column_stack(with_focal)),
                         rms_clock_shift_px=rms(residual(0., clock)),
                         track_shift_east_m=track[0], track_shift_north_m=track[1], track_shift_up_m=track[2],
                         clock_shift_ms=1000 * clock, pixel_shift_x_left=pixel[0], pixel_shift_y_left=pixel[1],
                         pixel_shift_x_right=pixel[2], pixel_shift_y_right=pixel[3]))
    return pd.DataFrame(rows)


def box_size_tables(boxes, points, cameras):
    """Box width times stereo range, per camera and by range.

    If the metric scale of the camera model is right, the implied width stays
    constant with range (log-log slope of pixel width against range near -1)
    and is close to the size of the airframe.
    """
    stereo = points[(points.split != 'calibration') & points.depth_ok].set_index('frame_index')
    boxes = boxes[boxes.frame_index.isin(stereo.index)].copy()
    column = np.where(boxes.camera_id == 'left', 'range_stereo', 'range_stereo_right')
    boxes['range_m'] = [stereo.at[f, c] for f, c in zip(boxes.frame_index, column)]
    boxes['split'] = stereo.loc[boxes.frame_index, 'split'].to_numpy()
    focal = boxes.camera_id.map({name: cameras[name].focal_px for name in cameras})
    boxes['implied_width_m'] = boxes.width_px * boxes.range_m / focal
    boxes['implied_height_m'] = boxes.height_px * boxes.range_m / focal
    spread = lambda s: float(1.4826 * np.median(np.abs(s - np.median(s))) / np.median(s))
    rows = []
    for name, g in boxes.groupby('camera_id'):
        if len(g) < 6:
            continue
        validation = g[g.split == 'validation']
        rows.append(dict(camera=name, n=len(g),
                         loglog_slope_width=np.polyfit(np.log(g.range_m), np.log(g.width_px), 1)[0],
                         loglog_slope_height=np.polyfit(np.log(g.range_m), np.log(g.height_px), 1)[0],
                         implied_width_m=g.implied_width_m.median(), implied_width_spread=spread(g.implied_width_m.to_numpy()),
                         implied_height_m=g.implied_height_m.median(),
                         implied_width_validation_m=validation.implied_width_m.median() if len(validation) else np.nan,
                         range_p10_m=g.range_m.quantile(.1), range_p90_m=g.range_m.quantile(.9)))
    boxes['range_bin'] = pd.cut(boxes.range_m, [0, 10, 14, 18, 22, 26, 32, 60])
    by_range = boxes.groupby(['camera_id', 'range_bin'], observed=True).agg(
        n=('width_px', 'size'), range_m=('range_m', 'median'), width_px=('width_px', 'median'),
        implied_width_m=('implied_width_m', 'median'), implied_height_m=('implied_height_m', 'median')).reset_index()
    return pd.DataFrame(rows), by_range


# ---- calibration with the camera separation forced ----

def calibration_residuals(cameras, reviewed, reference):
    """Telemetry projection minus reviewed pixel: one array per camera (n x 2)."""
    return np.array([project(cameras[name], reference(reviewed[:, 0] + cameras[name].export_to_srt_s))[0]
                     - reviewed[:, 1 + 2 * i:3 + 2 * i] for i, name in enumerate(('left', 'right'))])


def separation(cameras):
    return float(np.linalg.norm(cameras['right'].centre - cameras['left'].centre))


def _pair_from(p, length, template):
    """Two cameras from: midpoint, direction of the line between them, and per camera rotation, log focal, clock."""
    axis = np.array([np.cos(p[3]) * np.cos(p[4]), np.sin(p[3]) * np.cos(p[4]), np.sin(p[4])])
    distance = np.exp(p[15]) if length is None else length
    pair = {}
    for i, (name, sign) in enumerate((('left', -1), ('right', 1))):
        centre = p[:3] + sign * distance * .5 * axis
        v = p[5 + 5 * i:10 + 5 * i]
        rot = Rotation.from_rotvec(v[:3]).as_matrix()
        focal, old = np.exp(v[3]), template[name]
        K = np.array([[focal, 0, old.K[0, 2]], [0, focal, old.K[1, 2]], [0, 0, 1.]])
        pair[name] = CameraModel(K, rot, -rot @ centre, float(v[4]), old.frame_offset, old.nominal_export_to_srt_s,
                                 old.image_size)
    return pair


def fit_pair(cameras, reviewed, reference, length=None, focal_35mm=27., midpoint=None, yaw=None, pitch=None,
             clock=0., scale=1., tie_clock=False):
    """Joint fit of both cameras to the reviewed pairs, with their separation free (length=None) or forced.

    The separation is a parameter of the model itself: the two optical centres
    are always midpoint -/+ half the length along one direction, so nothing is
    rescaled after the fit.
    """
    left_c, right_c = cameras['left'].centre, cameras['right'].centre
    u = (right_c - left_c) / separation(cameras)
    midpoint = (left_c + right_c) / 2 if midpoint is None else midpoint
    yaw = np.arctan2(u[1], u[0]) if yaw is None else yaw
    pitch = np.arcsin(u[2]) if pitch is None else pitch
    width, height = cameras['left'].image_size
    f0 = focal_35mm * np.hypot(width, height) / np.hypot(36, 24)
    pars, lower, upper = [*midpoint, yaw, pitch], [-np.inf] * 5, [np.inf] * 5
    for name in ('left', 'right'):
        camera = cameras[name]
        nominal = camera.export_to_srt_s if camera.nominal_export_to_srt_s is None else camera.nominal_export_to_srt_s
        pars.extend([*Rotation.from_matrix(camera.R).as_rotvec(), np.log(camera.focal_px * scale),
                     camera.export_to_srt_s + clock])
        lower.extend([-np.inf] * 3 + [np.log(.6 * f0), nominal - 3])
        upper.extend([np.inf] * 3 + [np.log(2.2 * f0), nominal + 2])
    if length is None:
        pars.append(np.log(separation(cameras)))
        lower.append(np.log(.1))
        upper.append(np.log(50.))
    free = np.ones(len(pars), bool)
    if tie_clock:
        free[[9, 14]] = False
    pars = np.array(pars)

    def build(x):
        p = pars.copy()
        p[free] = x
        return _pair_from(p, length, cameras)

    fit = least_squares(lambda x: calibration_residuals(build(x), reviewed, reference).ravel(), pars[free],
                        bounds=(np.array(lower)[free], np.array(upper)[free]), loss='soft_l1', f_scale=20,
                        x_scale='jac', max_nfev=700, ftol=1e-10, gtol=1e-10, xtol=1e-10)
    pair = build(fit.x)
    depth = min((project(pair[name], reference(reviewed[:, 0] + pair[name].export_to_srt_s))[1] > 0).mean()
                for name in pair)
    info = dict(cost=float(fit.cost), converged=bool(fit.success), depth_fraction=float(depth),
                nfev=int(fit.nfev), bound_hits=int(np.count_nonzero(fit.active_mask)))
    return info, pair


def fit_forced_separation(cameras, reviewed, reference, length, focal_35mm=27.):
    """Best of several starting points with the separation forced to `length` metres."""
    left_c, right_c = cameras['left'].centre, cameras['right'].centre
    u = (right_c - left_c) / separation(cameras)
    yaw, pitch = np.arctan2(u[1], u[0]), np.arcsin(u[2])
    starts = {'mid': {}, 'left': dict(midpoint=left_c + length / 2 * u), 'right': dict(midpoint=right_c - length / 2 * u),
              'near': dict(scale=.72), 'far': dict(scale=1.27), 'earlier': dict(clock=-.6), 'later': dict(clock=.6),
              'yaw_plus': dict(yaw=yaw + .7), 'yaw_minus': dict(yaw=yaw - .7), 'nominal': dict(clock=.72, scale=.85),
              'reverse': dict(yaw=yaw + np.pi, pitch=-pitch)}
    fits = [(label, *fit_pair(cameras, reviewed, reference, length, focal_35mm, **kw)) for label, kw in starts.items()]
    usable = [f for f in fits if f[1]['converged'] and f[1]['depth_fraction'] >= .95]
    if not usable:
        raise ValueError(f'no usable fit with the separation forced to {length} m')
    label, info, pair = min(usable, key=lambda f: f[1]['cost'])
    costs = [f[1]['cost'] for f in fits]
    return dict(info, start=label, starts=len(fits), cost_min=min(costs), cost_max=max(costs)), pair


def describe_pair(label, pair, reviewed, reference, info=None):
    error = np.linalg.norm(calibration_residuals(pair, reviewed, reference), axis=2)
    row = dict(model=label, separation_m=separation(pair), focal_left_px=pair['left'].focal_px,
               focal_right_px=pair['right'].focal_px, clock_left_s=pair['left'].export_to_srt_s,
               clock_right_s=pair['right'].export_to_srt_s, median_left_px=np.median(error[0]),
               median_right_px=np.median(error[1]), median_both_px=np.median(error), p90_px=np.percentile(error, 90))
    return dict(row, **(info or {}))


def camera_parameters(pair):
    """The pair in the layout of camera_parameters.json."""
    return {name: dict(camera_id=name, image_size=list(c.image_size), focal_px=c.focal_px, K=c.K.tolist(),
                       R_world_to_camera=c.R.tolist(), t_world_to_camera=c.t.tolist(),
                       camera_center_world=c.centre.tolist(), export_to_srt_s=c.export_to_srt_s,
                       nominal_export_to_srt_s=c.nominal_export_to_srt_s, export_frame_offset=c.frame_offset)
            for name, c in pair.items()}


def separation_table(cameras, reviewed, reference, lengths, output_dir=None, focal_35mm=27.):
    """Calibration residual of the stored cameras, of a free refit, and of each forced separation.

    Each forced separation is fitted twice: with the camera clocks free, and
    with the stored clocks. The second keeps the accepted pixel pairs in step,
    so it is the one to pass back to this script for the box-size check.
    """
    rows = [describe_pair('stored', cameras, reviewed, reference)]
    info, free = fit_pair(cameras, reviewed, reference, None, focal_35mm)
    rows.append(describe_pair('free refit', free, reviewed, reference, info))
    for length in lengths:
        info, pair = fit_forced_separation(cameras, reviewed, reference, length, focal_35mm)
        tied_info, tied = fit_pair(cameras, reviewed, reference, length, focal_35mm, tie_clock=True)
        for label, suffix, details, model in ((f'forced {length:g} m', '', info, pair),
                                              (f'forced {length:g} m, stored clocks', '_stored_clocks', tied_info, tied)):
            rows.append(describe_pair(label, model, reviewed, reference, details))
            if output_dir is not None:
                path = Path(output_dir) / f'camera_parameters_separation_{length:g}m{suffix}.json'
                path.write_text(json.dumps(camera_parameters(model), indent=2), encoding='utf-8')
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--positions-csv', required=True, help='positions_5hz.csv or gps_localization.csv')
    parser.add_argument('--camera-parameters', required=True, help='camera_parameters.json (kept outside the repository)')
    parser.add_argument('--srt-path', required=True, help='DJI telemetry .SRT')
    parser.add_argument('--reviewed-pairs', help='hand-checked calibration pairs; adds the calibration interval')
    parser.add_argument('--box-sizes-csv', help='box_sizes.csv from stereo_recovery.py; enables the box-size check')
    parser.add_argument('--force-separation-m', type=float, nargs='*', default=[],
                        help='camera separations to force in a refit (needs --reviewed-pairs)')
    parser.add_argument('--focal-35mm-equivalent', type=float, default=27., help='nominal focal length, for the fit bounds')
    parser.add_argument('--output-dir', default='outputs/diagnostics')
    args = parser.parse_args()

    cameras = load_cameras(args.camera_parameters)
    reference = Reference.from_srt(args.srt_path)
    reviewed = load_reviewed_pairs(args.reviewed_pairs) if args.reviewed_pairs else None
    positions = pd.read_csv(args.positions_csv, encoding='utf-8-sig')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 220, 'display.max_columns', 40)

    points = collect_points(positions, cameras, reference, reviewed)
    tables = dict(offsets=offset_table(points), angles=angle_table(points),
                  pixel_corrections=pixel_correction_table(points, cameras, reference))
    if args.box_sizes_csv:
        tables['box_size'], tables['box_size_by_range'] = box_size_tables(pd.read_csv(args.box_sizes_csv), points, cameras)
    if reviewed is not None:
        tables['camera_separation'] = separation_table(cameras, reviewed, reference, args.force_separation_m, out,
                                                       args.focal_35mm_equivalent)
    keep = ['split', 'source', 'frame_index', 'export_time_s', 'e_east', 'e_north', 'e_up', 'e_norm', 'e_range',
            'range_stereo', 'd_elevation_deg', 'd_azimuth_deg', 'range_ratio_pct', 'reprojection_px', 'ray_angle_deg',
            'rx_left', 'ry_left', 'rx_right', 'ry_right']
    points[keep].to_csv(out / 'error_points.csv', index=False)
    for name, table in tables.items():
        table.to_csv(out / f'{name}.csv', index=False)
        print(f'\n== {name} ==')
        print(table.round(3).to_string(index=False))
    summary = {name: json.loads(table.to_json(orient='records')) for name, table in tables.items()
               if name != 'box_size_by_range'}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
