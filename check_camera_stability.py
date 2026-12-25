"""Measure whether a fixed camera, or its image, moved during a recording.

Calibration assumes static cameras. I test that directly from the video, with
no position reference: frames taken at regular intervals are registered to a
reference frame using matched background features, and the shift of the image
centre is reported in pixels. The three image thirds are also registered
separately, so that clouds moving across the sky cannot pass for camera motion.
Phase correlation gives a second, independent estimate.
"""
from pathlib import Path
import argparse
import csv

import av
import cv2
import numpy as np


def grab_frames(video, times_s):
    """Decode the first frame at or after each requested time (seconds from the start of the video)."""
    frames = {}
    with av.open(str(video)) as movie:
        stream = movie.streams.video[0]
        stream.codec_context.thread_type = 'AUTO'
        base = float(stream.time_base)
        for wanted in sorted(times_s):
            movie.seek(int(max(wanted - 1.0, 0.) / base), stream=stream)
            for frame in movie.decode(video=0):
                if frame.pts is not None and frame.pts * base >= wanted - 1e-6:
                    frames[wanted] = cv2.cvtColor(frame.to_ndarray(format='bgr24'), cv2.COLOR_BGR2GRAY)
                    break
    return frames


def features(gray):
    return cv2.ORB_create(nfeatures=8000, fastThreshold=7).detectAndCompute(gray, None)


def register(reference, current, shape, rows=None):
    """Similarity transform from the reference frame to the current one, fitted with RANSAC.

    Returns the shift of the image centre (dy < 0 means the content moved up),
    the rotation, the scale and the number of inlier matches, or None when too
    few features match. `rows` restricts the matches to a band of image rows.
    """
    (key_a, des_a), (key_b, des_b) = reference, current
    if des_a is None or des_b is None or len(key_a) < 20 or len(key_b) < 20:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(des_a, des_b)
    src = np.float32([key_a[m.queryIdx].pt for m in matches])
    dst = np.float32([key_b[m.trainIdx].pt for m in matches])
    if rows is not None:
        keep = (src[:, 1] >= rows[0]) & (src[:, 1] < rows[1])
        src, dst = src[keep], dst[keep]
    if len(src) < 20:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0,
                                                  maxIters=5000, confidence=0.999)
    if matrix is None:
        return None
    height, width = shape
    centre = np.array([(width - 1) / 2, (height - 1) / 2, 1.0])
    shift = matrix @ centre - centre[:2]
    return dict(dx=float(shift[0]), dy=float(shift[1]),
                rotation_deg=float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))),
                scale=float(np.hypot(matrix[0, 0], matrix[1, 0])), inliers=int(inliers.sum()))


def phase_shift(reference, current):
    """Shift between two frames from phase correlation of edge images of the lower two thirds."""
    top = reference.shape[0] // 3
    a, b = [cv2.Laplacian(cv2.GaussianBlur(image[top:], (0, 0), 2).astype(np.float32), cv2.CV_32F)
            for image in (reference, current)]
    (dx, dy), _ = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
    return float(dx), float(dy)


def measure(video, times_s, reference_s):
    frames = grab_frames(video, set(times_s) | {reference_s})
    if reference_s not in frames:
        raise ValueError(f'No frame at the reference time {reference_s} s in {video}')
    shape = frames[reference_s].shape
    found = {t: features(image) for t, image in frames.items()}
    bands = {'top': (0, shape[0] / 3), 'middle': (shape[0] / 3, 2 * shape[0] / 3), 'bottom': (2 * shape[0] / 3, shape[0])}
    rows = []
    for t in sorted(frames):
        row = dict(video=Path(video).name, time_s=t)
        whole = register(found[reference_s], found[t], shape)
        row.update(whole or dict(dx=np.nan, dy=np.nan, rotation_deg=np.nan, scale=np.nan, inliers=0))
        for name, band in bands.items():
            part = register(found[reference_s], found[t], shape, band)
            row[f'dy_{name}'] = part['dy'] if part else np.nan
        row['phase_dx'], row['phase_dy'] = phase_shift(frames[reference_s], frames[t])
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--video', action='append', required=True, help='video file; repeat for each camera')
    parser.add_argument('--start-s', type=float, default=5.)
    parser.add_argument('--end-s', type=float, required=True)
    parser.add_argument('--every-s', type=float, default=10.)
    parser.add_argument('--reference-s', type=float, help='time of the reference frame (default: the first sample)')
    parser.add_argument('--output', type=Path, default=Path('outputs/camera_stability.csv'))
    args = parser.parse_args()

    times = [float(t) for t in np.arange(args.start_s, args.end_s + 1e-9, args.every_s)]
    reference = times[0] if args.reference_s is None else args.reference_s
    rows = [row for video in args.video for row in measure(video, times, reference)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for video in args.video:
        mine = [r for r in rows if r['video'] == Path(video).name]
        dx, dy = np.array([r['dx'] for r in mine]), np.array([r['dy'] for r in mine])
        print(f"{Path(video).name}: {len(mine)} frames, image shift range dx {np.nanmax(dx) - np.nanmin(dx):.1f} px, "
              f"dy {np.nanmax(dy) - np.nanmin(dy):.1f} px, median inliers {int(np.median([r['inliers'] for r in mine]))}")
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
