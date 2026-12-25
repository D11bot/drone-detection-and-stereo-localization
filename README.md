# Drone Detection and Stereo 3D Localization

I built a Python workflow to detect a small drone in stereo camera images and estimate its 3D position. It combines YOLO26s detection, camera calibration, time alignment, and triangulation.

## Highlights

- **Drone detection:** Detected 73 of 78 annotated drone instances
  (5 false negatives, 1 false positive) across 82 held-out
  validation images.

- **Stereo localization for validation:** 33 of 41 stereo pairs
  produced valid 3D estimates (80.5% coverage), with a median
  difference of 0.91 m from DJI telemetry.

- **Stereo localization for later same-flight test:** 21 of 42
  stereo pairs produced valid 3D estimates (50.0% coverage),
  with a median difference of 1.18 m from DJI telemetry.

- **Follow-up, tracking with a single-view fallback:** on a later
  5 Hz evaluation of the same-flight test, coverage rose from 71.4%
  (stereo only) to 80.0% in real time and 96.7% offline.

- **Follow-up, independent check with RTK ground truth:** the same
  two-camera recipe reached a median 3D error of 0.08 to 0.16 m at
  48 to 69 m range on the public ETH drone-tracking data.

## Overview

This repository contains the code I wrote for a team project during my MSc studies in Image Analysis and Machine Learning at Uppsala University.

Flight01 is a stereo recording our team captured for this project: two cameras filmed a fast-moving DJI drone against complex outdoor backgrounds, so that detection and localization could be tested under realistic conditions. The drone's DJI flight telemetry serves as the position reference.

My work covered:

- Preparing Anti-UAV300 training data and fine-tuning YOLO26s for drone detection.
- Comparing full-frame and overlapping-tile inference on stereo images.
- Estimating camera poses, focal lengths, and time offsets using reviewed observations and DJI telemetry.
- Matching left and right observations, triangulating 3D positions, and evaluating the results.

The repository includes the training, detection, and localization scripts, unit tests, and a synthetic example.

## Pipeline

The detector provides 2D observations from both cameras. Camera calibration uses manually reviewed drone centers and DJI telemetry from the calibration interval. The localization stage aligns the observations in time, triangulates positions, and applies geometric checks.

```mermaid
flowchart TD
    A["Anti-UAV300 training videos"] --> B["Fine-tune YOLO26s"]
    B --> C["Drone detector"]
    D["Left and right camera frames"] --> E["2D drone detections"]
    C --> E
    F["Reviewed calibration points + DJI telemetry"] --> G["Estimate camera parameters and time offsets"]
    E --> H["Time-align left and right observations"]
    G --> H
    H --> I["Stereo triangulation"]
    I --> J{"Geometry checks pass?"}
    J -->|Yes| K["Report 3D position and compare with telemetry"]
    J -->|No| L["Reject candidate"]
```

The synthetic example in Getting started generates camera observations to exercise the localization pipeline.

## Method

### 1. Drone detection

I fine-tuned `yolo26s.pt` for single-class drone detection using visible-light sequences from Anti-UAV300. The training script samples video frames, converts bounding boxes to YOLO format, includes empty background frames, and splits the data by **whole video**. It exports the trained model as `anti_uav_best.pt`.

I compared three inference methods on the exported stereo images:

| Method | Processing |
| --- | --- |
| Full-frame (`whole`) | Run YOLO26s on the entire image. |
| Tiled (`tiled`) | Combine full-frame predictions with predictions from overlapping tiles, then apply class-aware NMS. |
| Tiled + merging (`tiled_merged`) | Further merge overlapping boxes from the combined predictions. |

I also fine-tuned the detector with challenging Flight01 backgrounds. This increased false positives on the held-out validation images, so I selected the Anti-UAV300-trained model for localization.

### 2. Camera calibration

I matched manually reviewed 2D drone centers with 3D positions from DJI telemetry in the calibration interval. Positions use a local **East / North / DJI-relative-height** coordinate system.

I initialized the camera poses with **PnP-RANSAC** and refined the poses, effective focal lengths, and time offsets using robust nonlinear least squares. I evaluated the fitted models with reprojection residuals and positive-depth checks. Camera separation and orientation were estimated from the observations.

### 3. Stereo triangulation

After calibration, I kept the camera models fixed. I matched left and right observations by corrected timestamps, using nearby detections or interpolation within the same data split.

I converted the observations to camera rays and triangulated a 3D position. Estimates passed checks for positive depth, ray intersection angle, and stereo reprojection error. I compared the accepted positions with DJI telemetry at the corresponding times.

## Experimental results

I evaluated detection and localization on Flight01, a separate recording from the Anti-UAV300 training data.

### Detection on held-out validation images

These results were obtained with the Anti-UAV300-trained detector using combined full-frame and tiled inference (`full_merged` in the original evaluation). Localization in this code uses the `tiled_merged` detections.

| Metric | Result |
| --- | ---: |
| Stereo image pairs | 41 |
| Images | 82 |
| Manually annotated drone instances | 78 |
| True positives | 73 |
| False positives | 1 |
| False negatives | 5 |

The detection counts come from manually annotated validation images.

### Stereo localization

| Metric | Validation | Same-flight test |
| --- | ---: | ---: |
| Stereo pairs | 41 | 42 |
| Valid 3D estimates | 33 | 21 |
| Localization coverage | 80.5% | 50.0% |
| Median 3D difference from DJI telemetry | 0.91 m | 1.18 m |

The distance metric is the 3D difference from DJI telemetry. Validation and the later test use separate time intervals from the same flight. The table records results from the original Flight01 experiments.

### Data splits

I split Anti-UAV300 into training, validation, and internal test subsets by whole video sequence. For Flight01, I used these intervals:

| Export-relative interval | Purpose |
| --- | --- |
| 0 to less than 120 s | Camera calibration |
| 120 to less than 125 s | Excluded buffer |
| 125 to less than 166 s | Validation |
| 166 s onward | Same-flight test |

The buffer interval is excluded from fitting and evaluation.

### Failure analysis

- Additional fine-tuning on Flight01 backgrounds increased false positives on validation. I kept the Anti-UAV300-trained detector.
- The localization pipeline rejects pairs with missing detections, unavailable time-aligned observations, or failed geometry checks.
- Valid-estimate coverage decreased from 80.5% on validation to 50.0% in the later test interval. The localization script already records diagnostic counts and rejection-status breakdowns for each data split in `run_summary.json`. The follow-up experiments below look at where the later interval fails. On the 5 Hz grid, 60 of 210 test instants still have no stereo point after recovery: in 28 the drone is outside one camera's field of view, and 31 of the other 32 fall in one stretch where it flies in front of tree crowns.

## Follow-up experiments

After the experiments above I reviewed the method and extended it. These runs used a later version of the pipeline that evaluates at 5 Hz. It has four steps, each a script in this repository:

1. `detect_and_track.py` runs the detector on every sixth frame of both videos (whole frame plus overlapping tiles). In the frames between, it follows each detection with a template tracker (normalised cross-correlation) for at most 0.4 s.
2. `stereo_recovery.py` pairs and triangulates these observations on the 5 Hz grid, then recovers failed instants with candidates from background subtraction.
3. `stereo_tracking.py` fills the remaining gaps with a tracking filter and a single-view fallback.
4. `diagnose_errors.py` analyses the difference from telemetry.

The numbers below come from the notebook runs. The scripts here are ports of that code, and I checked that they reproduce the same numbers on the Flight01 recordings. The two tables written by the first step are byte-identical to the notebook's.

### How far the telemetry can be trusted

Most of the difference from DJI telemetry in the later test interval is a constant offset: 93% of the squared error, with about 0.3 m of scatter left once it is removed. I checked where it comes from:

- The cameras did not move. Static background stays within 2 px over the whole recording in both videos (`check_camera_stability.py`).
- The offset is small during calibration and grows afterwards, and it scales with distance from the cameras, which a fixed barometer offset would not do.
- With rigid cameras, this means the telemetry of the later interval disagrees with the telemetry used for calibration by about 0.8 m vertically and 0.7 m horizontally. DJI states a hovering accuracy of ±0.5 m vertically and ±1.5 m horizontally with satellite positioning: the horizontal change is well inside that range, and the vertical change is at the upper end of what it allows between two parts of a flight.

`diagnose_errors.py` computes the offset split, the dependence on distance, and the box-size check below.

So the difference from telemetry mixes localization error with reference error, and I do not claim absolute accuracy better than about 1 m on this flight. Two checks that need no position reference support the stereo geometry: the median stereo reprojection error stays between 0.5 and 2.4 px across the image, and the width of the detection box times the stereo range is constant with range (0.33 m, spread 10 to 13%), close to the size of the airframe.

### Tracking filter and single-view fallback

`stereo_tracking.py` runs a constant-velocity Kalman filter over the accepted stereo points. At an instant where stereo failed, it picks the left/right candidate pair that agrees with its prediction, or updates from one camera alone: the pixel gives the direction, and the width of a detector box gives a rough range. A backward smoothing pass gives the offline result. Telemetry is not used inside the loop, and the filter is tuned on the validation interval only.

Coverage of the same-flight test (210 instants at 5 Hz), counting only points whose stated uncertainty is within 1 m:

| Output | Covered instants | Coverage |
| --- | ---: | ---: |
| Stereo only | 150 | 71.4% |
| Real time (past frames only) | 168 | 80.0% |
| Offline (with backward smoothing) | 203 | 96.7% |

The added points differ from telemetry by a median of 1.16 m, against 1.13 m for the stereo points. To measure the fallback without telemetry, I hid one camera where stereo worked and compared the fallback with the stereo answer:

| Gap without the second camera | Offline error, median / P90 | Real-time error, median / P90 |
| --- | ---: | ---: |
| 1 s | 0.05 / 0.13 to 0.19 m | 0.20 to 0.29 / 0.83 to 0.99 m |
| 3 s | 0.24 to 0.39 / 0.86 to 1.04 m | 0.56 to 0.88 / 3.5 to 4.2 m |
| 6 s, direction only | 1.6 to 1.9 / 5.5 to 6.4 m | 4.5 to 4.8 / 16 to 17 m |
| 6 s, with range from box width | 0.81 / 2.29 m | 1.57 / 3.77 m |

Fallback points are less accurate than stereo points and degrade as the gap grows, so I report the three coverage figures separately. The stated uncertainty is also optimistic in the tail: the ratio of error to stated uncertainty has a median of 0.87 and a P90 of 2.8.

### Method check on data with RTK ground truth

`validate_on_eth_dataset.py` repeats the recipe on dataset 3 of the ETH drone-tracking datasets, which has an RTK trajectory, 2D labels, and surveyed camera positions. Each camera is calibrated against the trajectory on the first 120 s (pose, focal length, clock); the rest of the flight is triangulated with two cameras and compared with RTK.

| Camera pair | Baseline, estimated / surveyed | Median range | 3D error, median / P90 |
| --- | ---: | ---: | ---: |
| cam2 + cam4 | 105.63 / 105.69 m | 48.0 m | 0.08 / 0.15 m |
| cam4 + cam5 | 55.18 / 55.03 m | 69.0 m | 0.16 / 0.41 m |
| cam2 + cam5 | 89.36 / 89.39 m | 59.6 m | 0.10 / 0.28 m |

The same script then corrupts the reference inside the calibration window only and scores against the clean trajectory (two pairs, six random draws each):

| Error added to the reference | Median 3D error | Points passing the geometry checks |
| --- | ---: | ---: |
| None | 0.09, 0.23 m | 396, 416 |
| White noise, 0.2 m | 0.21, 0.39 m | 388, 417 |
| Slow drift, 0.5 m horizontal and 0.3 m vertical | 0.60, 1.61 m | 134, 191 |
| Slow drift, 1.0 m and 0.5 m | 3.49, 3.14 m | 52, 215 |
| Slow drift, 0.5 m and 0.3 m, with a 300 s calibration window | 0.32, 0.45 m | 392, 409 |

With an accurate reference the recipe is accurate to one or two decimetres, and the simple camera model (one focal length, no distortion) is not the bottleneck. A slowly drifting reference of the size expected from consumer drone telemetry is enough to push the error to about 1 m and to lower coverage, and a longer calibration window largely averages it out. The ETH baselines (55 to 106 m) are much longer than mine, so the absolute numbers do not transfer directly.

## Repository structure

```text
drone-detection-and-stereo-localization/
├── README.md
├── requirements.txt
├── .gitignore
├── train_anti_uav.py
├── flight01_detection.py
├── flight01_gps_localization.py
├── detect_and_track.py
├── stereo_recovery.py
├── stereo_tracking.py
├── diagnose_errors.py
├── check_camera_stability.py
├── validate_on_eth_dataset.py
├── examples/
│   ├── generate_synthetic_flight01.py
│   ├── detection_config.example.json
│   ├── camera_parameters.example.json
│   └── reviewed_pairs.example.csv
└── tests/
    ├── synthetic_rig.py
    ├── test_core.py
    ├── test_detect_and_track.py
    ├── test_recovery.py
    ├── test_tracking.py
    ├── test_diagnostics.py
    └── test_stability.py
```

## Getting started

Use Python 3.11 or newer and install the dependencies in `requirements.txt`. The detection script was developed with `ultralytics==8.4.166`.

```bash
python -m pip install -r requirements.txt
```

### Run a synthetic localization example

The synthetic example generates 2D detections using camera projections and exercises calibration, time alignment, and stereo localization.

First, generate the fictional inputs:

```bash
python examples/generate_synthetic_flight01.py --output-dir synthetic_flight01
```

Then run the localization pipeline:

```bash
python flight01_gps_localization.py --results-path synthetic_flight01 --srt-path synthetic_flight01/flight_telemetry.srt --metadata-path synthetic_flight01/extractedVideoMetadata.txt --output-root outputs
```

The generator produces `predictions_tiled_merged.csv`, `run_info.json`, `flight_telemetry.srt`, and `extractedVideoMetadata.txt` with fictional values. The localization code writes camera parameters, estimated time offsets, 3D coordinates, CSV/JSON summaries, and diagnostic figures to a timestamped output directory.

### Train the drone detector

The training script uses the public Anti-UAV300 archive from `VoyageWang/antiuav` on Hugging Face. It also accepts a local archive through `--archive`. A CUDA GPU is recommended for training.

```bash
python train_anti_uav.py --work-dir anti_uav_work --epochs 30
```

The resulting model is exported to:

```text
anti_uav_work/exported_model/anti_uav_best.pt
```

The Anti-UAV300 test subset is an internal whole-video split. Flight01 uses the separate time-based intervals listed above.

### Run detection on exported stereo images

Set `export_zip` and `weights` in `examples/detection_config.example.json` to your stereo-frame export ZIP and trained YOLO checkpoint. The example uses CPU inference. To use already-extracted images instead, set `export_zip` to `null` and add the `left_csv`, `right_csv`, `left_images`, and `right_images` keys with the corresponding manifest and image-directory paths:

```bash
python flight01_detection.py --config examples/detection_config.example.json
```

The detector exports per-camera predictions, frame summaries, timing statistics, and candidate stereo pairs. I calculated TP, FP, and FN using manual annotations.

### Detect and track in the two videos

`detect_and_track.py` writes the two tables that the 5 Hz evaluation starts from. `yolo_anchors.csv` has one row per camera and evaluated frame. The box is kept only when the detector returned exactly one, so ambiguous frames are not used. `tracks.csv` has one row per camera and frame with the tracked position, where it came from (`yolo`, `track`, or `missing`), and the frame of the detection it started from. A track never crosses the boundary between validation and test. This step uses no camera geometry and no telemetry.

```bash
python detect_and_track.py --camera-parameters data/flight01/camera_parameters.json --left-video data/flight01/left.mov --right-video data/flight01/right.mov --weights anti_uav_work/exported_model/anti_uav_best.pt --output-dir data/flight01
```

From the camera file it reads only `export_frame_offset` and `image_size`. With two GPUs the two cameras run in parallel; on Flight01 this took about three minutes on two T4 GPUs.

### Run the 5 Hz evaluation with recovery

`stereo_recovery.py` pairs saved detections on a 5 Hz grid, triangulates them, and then decodes the frames of the failed instants to look for candidates (motion regions from background subtraction, and a low-threshold detector pass on the frame and on motion crops). A recovered point must pass the epipolar and reprojection checks and lie close to neighbouring accepted points. Telemetry is used for scoring only.

```bash
python stereo_recovery.py --camera-parameters data/flight01/camera_parameters.json --srt-path data/flight01/flight.srt --anchors-csv data/flight01/yolo_anchors.csv --tracks-csv data/flight01/tracks.csv --left-video data/flight01/left.mov --right-video data/flight01/right.mov --weights anti_uav_work/exported_model/anti_uav_best.pt --output-dir outputs/recovery
```

Inputs that I keep outside the repository (`data/` is ignored by Git):

- `camera_parameters.json`: both camera models in the layout that `flight01_gps_localization.py` writes, plus `export_frame_offset`, the number of frames cut from the start of each original video. `examples/camera_parameters.example.json` shows the layout with fictional values.
- `yolo_anchors.csv`, from `detect_and_track.py`: one row per camera and evaluated frame with `camera`, `tick` (export frame number), `x`, `y`, `w`, `h`, `conf` (the box, empty unless exactly one was detected), and `count` (number of detections).
- `tracks.csv`, from `detect_and_track.py`: one row per camera and frame with `camera`, `tick`, `x`, `y`, `origin`, and `anchor`.

It writes `positions_5hz.csv`, `candidates.csv` (single-camera candidates of the failed instants), `box_sizes.csv` (detector boxes on a sample of accepted frames), and `summary.json`. With `--skip-recovery` it stops after pairing the saved detections and needs neither videos nor weights. The frames of the failed instants are held in memory, about 6 MB each.

### Run the tracking filter on a localization result

`stereo_tracking.py` reads the positions and `camera_parameters.json` of a localization run. It tunes the filter on the validation interval, fills the failed instants, and runs the camera-dropout test. Single-camera candidates for the failed instants are optional (`--candidates-csv` with `frame_index`, `camera_id`, `x_px`, `y_px`, and optionally `width_px` and `kind`).

On the 1 Hz result:

```bash
python stereo_tracking.py --localization-csv outputs/<run>/gps_localization.csv --camera-parameters outputs/<run>/camera_parameters.json --output-dir outputs/tracking
```

On the 5 Hz result, with the candidates and the box width of the drone (left camera, then right; `implied_width_validation_m` in `outputs/diagnostics/box_size.csv`):

```bash
python stereo_tracking.py --localization-csv outputs/recovery/positions_5hz.csv --camera-parameters data/flight01/camera_parameters.json --candidates-csv outputs/recovery/candidates.csv --object-width-m 0.33 0.33 --output-dir outputs/tracking
```

It writes `tracking.csv`, `dropout_test.csv`, and `tracking_summary.json`.

### Run the error diagnostics

`diagnose_errors.py` triangulates the accepted pixel pairs again with the cameras it is given and writes four tables: the difference from telemetry split into a constant offset and scatter (`offsets.csv`), whether the offset behaves like a fixed distance or a fixed angle (`angles.csv`, `pixel_corrections.csv`), box width times stereo range (`box_size.csv`), and the calibration residual when the camera separation is forced to a given length (`camera_separation.csv`). It writes differences only, never telemetry coordinates.

```bash
python diagnose_errors.py --positions-csv outputs/recovery/positions_5hz.csv --camera-parameters data/flight01/camera_parameters.json --srt-path data/flight01/flight.srt --reviewed-pairs data/flight01/reviewed_pairs.csv --box-sizes-csv outputs/recovery/box_sizes.csv --force-separation-m 3 --output-dir outputs/diagnostics
```

`--reviewed-pairs` (layout in `examples/reviewed_pairs.example.csv`) adds the calibration interval and enables the separation check. Each forced separation also writes a camera file to the output directory, which can be passed back as `--camera-parameters` to repeat the checks under that model. The first three tables also work on `gps_localization.csv` from the 1 Hz script, including the synthetic example.

### Check that the cameras stayed still

```bash
python check_camera_stability.py --video left.mov --video right.mov --end-s 200 --every-s 10
```

The output lists the shift of static image content at each sampled time, for the whole image, for each image third, and from phase correlation.

### Reproduce the check on the ETH data

The script downloads the text files it needs (labels, trajectory, calibration, camera positions; a few megabytes) and runs on a CPU in about a minute.

```bash
python validate_on_eth_dataset.py --data-dir data/eth_dataset3 --output-dir outputs/eth_validation
```

### Run tests

```bash
python -m unittest discover -s tests -v
```

## Limitations

- Calibration assumes static cameras, an image-centered principal point, and zero lens distortion. The static-camera assumption held for Flight01 (background shift within 2 px).
- Time alignment estimates a constant offset for each camera. Clock drift remains unmodeled.
- Triangulation requires suitable observations in both views. Missing or ambiguous detections lower 3D coverage.
- Reproducing the 5 Hz figures needs the original recordings, telemetry, detector weights, and camera parameters, which are kept outside the repository.
- DJI telemetry provides the positioning reference for both calibration and evaluation. It disagrees with itself by about 0.8 m over this flight, so absolute accuracy is known only to about 1 m.
- Calibration uses the first 120 s. The ETH experiment suggests that a longer calibration window reduces the effect of a drifting reference.
- Points from the single-view fallback are less accurate than stereo points, and their stated uncertainty is optimistic in the tail.
- Evaluation covers one flight. Further flights and independent camera measurements would help test generalization.

## Data and acknowledgments

The training code uses YOLO26s from [Ultralytics](https://github.com/ultralytics/ultralytics) and visible-light sequences from the [Anti-UAV project](https://github.com/ZhaoJ9014/Anti-UAV). The dataset archive is available on [Hugging Face](https://huggingface.co/datasets/VoyageWang/antiuav/tree/main). The corresponding licenses and dataset terms apply.

The method check uses dataset 3 of the [ETH drone-tracking datasets](https://github.com/CenekAlbl/drone-tracking-datasets), introduced in Li et al., "Reconstruction of 3D flight trajectories from ad-hoc camera networks" ([IROS 2020](https://doi.org/10.1109/IROS45743.2020.9341479)).

This repository contains my Python code, tests, configuration examples, and synthetic observations. Original flight recordings, telemetry, camera metadata, fitted camera parameters, reviewed calibration points, and trained model weights are kept outside the repository.
