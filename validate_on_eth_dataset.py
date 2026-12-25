"""Check the two-camera recipe on a public dataset with centimetre ground truth.

The ETH drone-tracking-datasets (Li et al., IROS 2020) film a hexacopter with
consumer cameras and record its position with RTK. Dataset 3 also has surveyed
camera positions. I repeat the Flight01 recipe on it: calibrate each camera
against the reference trajectory on an early window (pose, focal length,
clock), triangulate the later part with two cameras, and compare with the RTK
truth. A second experiment corrupts the reference inside the calibration window
to show what an inaccurate reference, such as consumer drone telemetry, does.

Only small text files are downloaded (2D labels, trajectory, calibration,
camera positions). No detector and no GPU are needed.
"""
from pathlib import Path
import argparse
import csv
import itertools
import json
import urllib.request

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

SOURCE = 'https://raw.githubusercontent.com/CenekAlbl/drone-tracking-datasets/master/'
CAMERAS = {2: ('mate10', 'calibration/mate10/mate10_1.json'),
           4: ('sony5100', 'calibration/sony5100/sony5100.json'),
           5: ('sonyG', 'calibration/sonyG/sonyG_1.json')}
PAIRS = [(2, 4), (4, 5), (2, 5)]
RTK_HZ = 5.0


def fetch(data_dir):
    """Download the text files of dataset 3 that are not already present."""
    files = ['dataset3/trajectory/rtk.txt', 'dataset3/camera-locations/campos.txt']
    files += [f'dataset3/detections/cam{k}.txt' for k in CAMERAS] + [path for _, path in CAMERAS.values()]
    for relative in files:
        target = data_dir / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(SOURCE + relative, target)


def load(data_dir):
    rtk = np.loadtxt(data_dir / 'dataset3/trajectory/rtk.txt')
    surveyed = np.loadtxt(data_dir / 'dataset3/camera-locations/campos.txt')
    cameras = {}
    for k, (name, path) in CAMERAS.items():
        info = json.loads((data_dir / path).read_text())
        labels = np.loadtxt(data_dir / f'dataset3/detections/cam{k}.txt', skiprows=1)
        seen = (labels[:, 1] > 0) | (labels[:, 2] > 0)
        cameras[k] = dict(name=name, K=np.array(info['K-matrix'], float),
                          dist=np.r_[np.array(info['distCoeff'], float).ravel(), np.zeros(5)][:5],
                          fps=float(info['fps']), size=info['resolution'],
                          frames=labels[seen, 0], pixels=labels[seen, 1:3],
                          by_frame={int(f): (x, y) for f, x, y in labels[seen]},
                          rate=RTK_HZ / float(info['fps']),          # RTK samples per video frame
                          px=info['resolution'][0] / 1920.0)         # scale of pixel thresholds
    return rtk, surveyed, cameras


def trajectory_at(track, sample):
    """Linear interpolation of the trajectory at fractional sample indices."""
    sample = np.asarray(sample, float)
    lower = np.clip(np.floor(sample).astype(int), 0, len(track) - 2)
    weight = (sample - lower)[:, None]
    return track[lower] * (1 - weight) + track[lower + 1] * weight


def find_clock_offset(camera, track):
    """Offset b in `sample = rate * frame + b`, found by PnP inlier count over a grid."""
    def score(offset, step):
        frames, pixels = camera['frames'][::step], camera['pixels'][::step]
        sample = camera['rate'] * frames + offset
        inside = (sample >= 0) & (sample <= len(track) - 2)
        if inside.sum() < 40:
            return 0, None
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            trajectory_at(track, sample[inside]), pixels[inside].astype(np.float64), camera['K'], camera['dist'],
            iterationsCount=120, reprojectionError=8.0 * camera['px'], flags=cv2.SOLVEPNP_EPNP)
        return (len(inliers) if ok and inliers is not None else 0), (rvec, tvec)
    coarse = np.arange(-camera['rate'] * camera['frames'][-1], len(track), 5.0)
    start = coarse[int(np.argmax([score(b, 12)[0] for b in coarse]))]
    fine = np.arange(start - 6, start + 6.01, 0.5)
    offset = float(fine[int(np.argmax([score(b, 6)[0] for b in fine]))])
    inliers, pose = score(offset, 6)
    return offset, pose, inliers


def centre_of(camera):
    return np.array([(camera['size'][0] - 1) / 2, (camera['size'][1] - 1) / 2])


def project(camera, params, model, points):
    """params = rotation vector (3), centre (3), log focal, clock offset, clock rate."""
    rotation = Rotation.from_rotvec(params[:3]).as_matrix()
    local = (points - params[3:6]) @ rotation.T
    normal = local[:, :2] / np.maximum(local[:, 2:3], 1e-3)
    if model == 'phone':        # one focal length, image-centred principal point, no distortion (as for Flight01)
        return np.exp(params[6]) * normal + centre_of(camera)
    k1, k2, p1, p2, k3 = camera['dist']         # 'lab': the dataset's own intrinsics and distortion
    x, y = normal[:, 0], normal[:, 1]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    K = camera['K']
    return np.column_stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]])


def calibrate(camera, model, window, track, start=None):
    """Fit one camera to the reference trajectory inside a window of RTK samples."""
    sample = camera['rate'] * camera['frames'] + camera['offset']
    inside = (sample >= window[0]) & (sample < window[1])
    frames, pixels = camera['frames'][inside], camera['pixels'][inside]
    if start is None:
        rvec, tvec = camera['pnp']
        rotation = cv2.Rodrigues(rvec)[0]
        start = np.r_[Rotation.from_matrix(rotation).as_rotvec(), (-rotation.T @ tvec).ravel(),
                      np.log((camera['K'][0, 0] + camera['K'][1, 1]) / 2), camera['offset'], camera['rate']]
    free = np.ones(9, bool)
    free[6] = model == 'phone'
    lower = np.r_[[-np.inf] * 6, np.log(.5 * camera['K'][0, 0]), camera['offset'] - 15, camera['rate'] * .995][free]
    upper = np.r_[[np.inf] * 6, np.log(2 * camera['K'][0, 0]), camera['offset'] + 15, camera['rate'] * 1.005][free]

    def residual(x):
        params = start.copy()
        params[free] = x
        points = trajectory_at(track, params[8] * frames + params[7])
        return (project(camera, params, model, points) - pixels).ravel()
    fit = least_squares(residual, np.clip(start[free], lower + 1e-9, upper - 1e-9), bounds=(lower, upper),
                        loss='soft_l1', f_scale=10 * camera['px'], x_scale='jac', max_nfev=300)
    params = start.copy()
    params[free] = fit.x
    return params, float(np.median(np.linalg.norm(residual(fit.x).reshape(-1, 2), axis=1))), int(inside.sum())


def ray(camera, params, model, pixel):
    if model == 'phone':
        normal = (pixel - centre_of(camera)) / np.exp(params[6])
    else:
        normal = cv2.undistortPoints(pixel.reshape(1, 1, 2).astype(np.float64), camera['K'], camera['dist']).ravel()
    direction = np.r_[normal, 1.] @ Rotation.from_rotvec(params[:3]).as_matrix()
    return direction / np.linalg.norm(direction)


def pixel_at(camera, params, sample):
    """Label interpolated to an RTK sample time, or None when a neighbouring frame has no label."""
    frame = (sample - params[7]) / params[8]
    lower = int(np.floor(frame))
    a, b = camera['by_frame'].get(lower), camera['by_frame'].get(lower + 1)
    if a is None or b is None:
        return None
    weight = frame - lower
    return np.array(a) * (1 - weight) + np.array(b) * weight


def evaluate(cam_a, par_a, cam_b, par_b, model, first, last, truth):
    """Triangulate every RTK sample in [first, last) and compare with the clean trajectory."""
    rows = []
    for sample in np.arange(np.ceil(first), last):
        u, v = pixel_at(cam_a, par_a, sample), pixel_at(cam_b, par_b, sample)
        if u is None or v is None:
            continue
        d1, d2 = ray(cam_a, par_a, model, u), ray(cam_b, par_b, model, v)
        c1, c2 = par_a[3:6], par_b[3:6]
        along = np.linalg.lstsq(np.column_stack([d1, -d2]), c2 - c1, rcond=None)[0]
        point = (c1 + along[0] * d1 + c2 + along[1] * d2) / 2
        angle = np.degrees(np.arccos(np.clip(abs(d1 @ d2), 0, 1)))
        error = max(np.linalg.norm(project(cam_a, par_a, model, point[None])[0] - u),
                    np.linalg.norm(project(cam_b, par_b, model, point[None])[0] - v))
        accepted = along.min() > 0 and angle >= 1 and error <= 8 * max(cam_a['px'], cam_b['px'])
        reference = trajectory_at(truth, [sample])[0]
        distance = np.linalg.norm(reference - c1)
        rows.append((accepted, np.linalg.norm(point - reference), distance,
                     np.linalg.norm(point - c1) - distance, error))
    table = np.array(rows, float).reshape(-1, 5)
    return table[table[:, 0] == 1], len(table)


def match_surveyed(estimated, surveyed):
    """Rows of the surveyed positions whose mutual distances best fit the estimated cameras.

    The surveyed file uses its own coordinate system, so only distances can be
    compared. Matching by geometry also guards against a different row order.
    """
    names = list(estimated)
    spacing = np.linalg.norm(surveyed[:, None] - surveyed[None], axis=2)

    def mismatch(rows):
        return sum(abs(np.linalg.norm(estimated[a] - estimated[b]) - spacing[rows[i], rows[j]])
                   for (i, a), (j, b) in itertools.combinations(enumerate(names), 2))
    best = min(itertools.permutations(range(len(surveyed)), len(names)), key=mismatch)
    return dict(zip(names, best)), spacing


def slow_drift(rng, seconds, horizontal, vertical):
    """Smooth error made of three random sinusoids per axis, with periods of 40 to 150 s."""
    out = np.zeros((len(seconds), 3))
    for axis, rms in enumerate((horizontal, horizontal, vertical)):
        wave = sum(np.sin(2 * np.pi * seconds / rng.uniform(40, 150) + rng.uniform(0, 2 * np.pi)) for _ in range(3))
        out[:, axis] = wave / wave.std() * rms
    return out


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data-dir', type=Path, default=Path('data/eth_dataset3'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/eth_validation'))
    parser.add_argument('--calibration-s', type=float, default=120., help='length of the calibration window')
    parser.add_argument('--draws', type=int, default=6, help='random draws per noise setting')
    args = parser.parse_args()

    fetch(args.data_dir)
    rtk, surveyed, cameras = load(args.data_dir)
    for k, camera in cameras.items():
        camera['offset'], camera['pnp'], inliers = find_clock_offset(camera, rtk)
        print(f"cam{k} ({camera['name']}): clock offset {camera['offset']:.1f} RTK samples, {inliers} PnP inliers")

    clean, fits = [], {}
    for a, b in PAIRS:
        cam_a, cam_b = cameras[a], cameras[b]
        first = max(cam_a['rate'] * cam_a['frames'][0] + cam_a['offset'],
                    cam_b['rate'] * cam_b['frames'][0] + cam_b['offset'], 0)
        last = min(cam_a['rate'] * cam_a['frames'][-1] + cam_a['offset'],
                   cam_b['rate'] * cam_b['frames'][-1] + cam_b['offset'], len(rtk) - 2)
        window = (first, first + args.calibration_s * RTK_HZ)
        for model in ('phone', 'lab'):
            par_a, res_a, _ = calibrate(cam_a, model, window, rtk)
            par_b, res_b, _ = calibrate(cam_b, model, window, rtk)
            fits[a, b, model] = (par_a, par_b, window, last)
            accepted, seen = evaluate(cam_a, par_a, cam_b, par_b, model, window[1] + 5 * RTK_HZ, last, rtk)
            clean.append(dict(pair=f'cam{a}+cam{b}', camera_model=model, both_seen=seen, accepted=len(accepted),
                              error_median_m=float(np.median(accepted[:, 1])),
                              error_p90_m=float(np.quantile(accepted[:, 1], .9)),
                              range_median_m=float(np.median(accepted[:, 2])),
                              range_error_pct=float(100 * np.median(np.abs(accepted[:, 3]) / accepted[:, 2])),
                              reprojection_px=float(np.median(accepted[:, 4])),
                              baseline_estimated_m=float(np.linalg.norm(par_a[3:6] - par_b[3:6])),
                              calibration_residual_px=f'{res_a:.1f}/{res_b:.1f}'))
    estimated = {2: fits[2, 4, 'phone'][0][3:6], 4: fits[2, 4, 'phone'][1][3:6], 5: fits[4, 5, 'phone'][1][3:6]}
    rows_of, spacing = match_surveyed(estimated, surveyed)
    print('Surveyed rows matched to cameras by geometry:', rows_of)
    for row in clean:
        a, b = (int(name[3:]) for name in row['pair'].split('+'))
        row['baseline_surveyed_m'] = float(spacing[rows_of[a], rows_of[b]])

    rng = np.random.default_rng(7)
    seconds = np.arange(len(rtk)) / RTK_HZ
    settings = [('white 0.2 m', lambda: rng.normal(0, .2, rtk.shape), args.calibration_s),
                ('drift 0.5 m horizontal, 0.3 m vertical', lambda: slow_drift(rng, seconds, .5, .3), args.calibration_s),
                ('drift 1.0 m horizontal, 0.5 m vertical', lambda: slow_drift(rng, seconds, 1., .5), args.calibration_s),
                ('drift 0.5/0.3 m, 300 s window', lambda: slow_drift(rng, seconds, .5, .3), 300.)]
    noisy = []
    for a, b in PAIRS[:2]:
        cam_a, cam_b = cameras[a], cameras[b]
        par_a0, par_b0, window, last = fits[a, b, 'phone']
        test_from = window[0] + 305 * RTK_HZ            # the same test stretch for every setting
        for label, make, length in settings:
            medians, counts, baselines = [], [], []
            for _ in range(args.draws):
                reference = rtk + make()
                short = (window[0], window[0] + length * RTK_HZ)
                par_a, _, _ = calibrate(cam_a, 'phone', short, reference, par_a0)
                par_b, _, _ = calibrate(cam_b, 'phone', short, reference, par_b0)
                accepted, _ = evaluate(cam_a, par_a, cam_b, par_b, 'phone', test_from, last, rtk)
                medians.append(np.median(accepted[:, 1]))
                counts.append(len(accepted))
                baselines.append(np.linalg.norm(par_a[3:6] - par_b[3:6]))
            noisy.append(dict(pair=f'cam{a}+cam{b}', reference_error=label,
                              error_median_m=float(np.median(medians)), error_median_worst_m=float(np.max(medians)),
                              accepted=int(np.median(counts)), baseline_min_m=float(np.min(baselines)),
                              baseline_max_m=float(np.max(baselines)),
                              baseline_surveyed_m=float(spacing[rows_of[a], rows_of[b]])))
        accepted, _ = evaluate(cam_a, par_a0, cam_b, par_b0, 'phone', test_from, last, rtk)
        baseline = float(np.linalg.norm(par_a0[3:6] - par_b0[3:6]))
        noisy.append(dict(pair=f'cam{a}+cam{b}', reference_error='none', error_median_m=float(np.median(accepted[:, 1])),
                          error_median_worst_m=float(np.median(accepted[:, 1])), accepted=len(accepted),
                          baseline_min_m=baseline, baseline_max_m=baseline,
                          baseline_surveyed_m=float(spacing[rows_of[a], rows_of[b]])))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / 'eth_clean_reference.csv', clean)
    write_csv(args.output_dir / 'eth_noisy_reference.csv', noisy)
    for title, rows in (('Clean reference', clean), ('Reference corrupted inside the calibration window', noisy)):
        print('\n' + title)
        for row in rows:
            print('  ' + ', '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in row.items()))


if __name__ == '__main__':
    main()
