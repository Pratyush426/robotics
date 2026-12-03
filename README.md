# Real-Time Multi-Object Detection, Kalman Tracking & Monocular Range Estimation

A Python + OpenCV + Flask computer-vision and signal-processing pipeline for multi-object detection, constant-velocity Kalman filtering, optimal data association, and calibrated monocular range/bearing estimation.

## Pipeline Overview

1. **Detection (`detector.py`)**: Supports MobileNet-SSD (Caffe), MOG2 background subtraction, HOG pedestrian detection, and HSV color thresholding.
2. **State Estimation (`kalman.py`)**: Per-track linear Kalman filter implemented in NumPy.
3. **Data Association (`tracker.py`)**: Optimal 1-to-1 assignment via `scipy.optimize.linear_sum_assignment` on an IoU + centroid-distance cost matrix, with `min_hits` track birth and `max_age` track termination. A greedy `CentroidTracker` baseline is retained for ablation.
4. **Calibrated Geometry (`calibrate.py`, `analytics.py`)**: Checkerboard intrinsic calibration (`calibration.yaml`), point undistortion, pinhole distance estimation, and bearing angle calculation.
5. **Interfaces (`main.py`, `app.py`)**: OpenCV desktop HUD and Flask MJPEG streaming dashboard, with automatic fallback to `synthetic_demo.avi` when no webcam is attached.

---

## Kalman Filter Formulation (`kalman.py`)

Each track maintains an 8-dimensional state vector and 4-dimensional measurement vector:

$$\mathbf{x}_k = [c_x, c_y, w, h, v_x, v_y, v_w, v_h]^T, \qquad \mathbf{z}_k = [c_x, c_y, w, h]^T$$

With constant-velocity transition ($\Delta t = 1.0$ frame):

$$F = \begin{bmatrix} I_4 & \Delta t \, I_4 \\ 0_4 & I_4 \end{bmatrix}, \qquad H = \begin{bmatrix} I_4 & 0_4 \end{bmatrix}$$

- **Predict**: $\hat{\mathbf{x}}_{k|k-1} = F \hat{\mathbf{x}}_{k-1|k-1}$, $\quad P_{k|k-1} = F P_{k-1|k-1} F^T + Q$
- **Update**: $\mathbf{y}_k = \mathbf{z}_k - H \hat{\mathbf{x}}_{k|k-1}$, $\quad S_k = H P_{k|k-1} H^T + R$, $\quad K_k = P_{k|k-1} H^T S_k^{-1}$
- Covariance is updated using the Joseph form $(I - K_k H) P_{k|k-1} (I - K_k H)^T + K_k R K_k^T$ for numerical stability.
- $Q$, $R$, and $P_0$ are configured in `config.py` (`KF_Q_DIAG`, `KF_R_DIAG`, `KF_P0_DIAG`).

---

## Data Association (`tracker.py`)

- **Cost Matrix**: $C_{ij} = 1 - \text{IoU}(\hat{b}_i, d_j)$ when $\text{IoU} \ge \text{IOU\_THRESHOLD}$ (`0.3`). If $\text{IoU} < 0.3$ but centroid distance $\le \text{MAX\_DISTANCE}$ (`50` px), a fallback cost $1 + d_{ij}/\text{MAX\_DISTANCE}$ is used; otherwise the pair is gated out.
- **Assignment**: `scipy.optimize.linear_sum_assignment(C)` solves the bipartite matching problem.
- **Track Lifecycle**: New detections spawn tentative tracks and are confirmed after `KF_MIN_HITS = 3` hits. Unmatched tracks are Coast-predicted and deleted after `KF_MAX_AGE = 30` frames.

---

## Camera Calibration & Monocular Range (`calibrate.py`, `analytics.py`)

Run checkerboard calibration:
```bash
python calibrate.py --images path/to/checkerboard_imgs --cols 9 --rows 6 --square-size 0.025
```

When `calibration.yaml` is present, `analytics.py` undistorts bounding-box edge points with `cv2.undistortPoints` and computes:
- **Distance**: $d = \frac{W_{\text{known}} \cdot f_x}{w_{\text{px, undistorted}}}$
- **Bearing**: $\theta = \operatorname{atan2}(c_{x,\text{undistorted}} - c_{x,0}, f_x)$

If `calibration.yaml` is missing, it falls back to `FOCAL_LENGTH = 615` and a 60° horizontal FOV assumption with a `RuntimeWarning`.

---

## Evaluation & Reproduction

### 1. Unit Tests
```bash
pytest -v
```
Current status: **4 passed** (`tests/test_tracking_and_calibration.py`).

### 2. MOT17 Tracking Benchmark (`eval_mot.py`)
```bash
python eval_mot.py --mot-dir /path/to/MOT17/train --mode public
python eval_mot.py --mot-dir /path/to/MOT17/train --mode dnn
```
| Tracker | Mode | MOTA | IDF1 | ID Switches | FP | FN | CPU FPS |
|---|---|---:|---:|---:|---:|---:|---:|
| `centroid` | `public` | 43.73% | 44.14% | 7829 | 21198 | 160550 | 2684.8 |
| `hungarian` | `public` | 44.67% | 47.00% | 4027 | 19401 | 162970 | 2101.8 |
| `kalman_hungarian` | `public` | 44.84% | 49.84% | 2747 | 19592 | 163488 | 704.2 |

### 3. Monocular Distance & Bearing Error (`eval_distance.py`)
```bash
python eval_distance.py --csv path/to/distance_labels.csv --calibration calibration.yaml
```
- Distance MAE / MAPE: `TODO: run eval_distance.py`
- Angle MAE: `TODO: run eval_distance.py`

---

## Known Limitations

- **Monocular scale ambiguity**: Distance estimation assumes a fixed, known physical width (`KNOWN_WIDTH_PERSON = 0.5 m`); pose changes, partial occlusion, or non-standard object sizes introduce proportional range error.
- **Detector limits**: MobileNet-SSD (300×300 input) has low recall on small, distant, or heavily occluded pedestrians compared to modern detectors.
- **Constant-velocity assumption**: Rapid nonlinear accelerations or camera ego-motion violate the linear KF motion model.
