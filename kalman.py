import numpy as np
from config import KF_DT, KF_Q_DIAG, KF_R_DIAG, KF_P0_DIAG


def bbox_to_z(bbox):
    """Convert [x1, y1, x2, y2] bounding box to measurement [cx, cy, w, h]."""
    x1, y1, x2, y2 = bbox
    w = max(1.0, float(x2 - x1))
    h = max(1.0, float(y2 - y1))
    cx = float(x1) + w / 2.0
    cy = float(y1) + h / 2.0
    return np.array([cx, cy, w, h], dtype=np.float64)


def z_to_bbox(z):
    """Convert state/measurement [cx, cy, w, h, ...] to [x1, y1, x2, y2]."""
    cx, cy, w, h = float(z[0]), float(z[1]), max(1.0, float(z[2])), max(1.0, float(z[3]))
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))


class KalmanBoxTracker:
    """
    Constant-velocity linear Kalman filter for 2D bounding-box tracking.

    State vector x (8x1):       [cx, cy, w, h, vx, vy, vw, vh]^T
    Measurement vector z (4x1): [cx, cy, w, h]^T
    """

    def __init__(self, bbox, dt=KF_DT):
        self.dt = float(dt)

        # State transition matrix F (8x8): constant-velocity model
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = self.dt

        # Measurement matrix H (4x8): observe [cx, cy, w, h] directly
        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[:4, :4] = np.eye(4, dtype=np.float64)

        # Process and measurement noise covariances from config.py
        self.Q = np.diag(np.asarray(KF_Q_DIAG, dtype=np.float64))
        self.R = np.diag(np.asarray(KF_R_DIAG, dtype=np.float64))

        # Initial state and covariance
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = bbox_to_z(bbox)
        self.P = np.diag(np.asarray(KF_P0_DIAG, dtype=np.float64))

        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 0

    def predict(self):
        """Advance state by one time step: x_pred = F x, P_pred = F P F^T + Q."""
        # Prevent negative width/height after velocity extrapolation
        if self.x[2] + self.x[6] * self.dt <= 0:
            self.x[6] = 0.0
        if self.x[3] + self.x[7] * self.dt <= 0:
            self.x[7] = 0.0

        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1

        return self.get_state()

    def update(self, bbox):
        """Update state with observed bounding box [x1, y1, x2, y2]."""
        z = bbox_to_z(bbox)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        # Solve S^T K^T = (P H^T)^T for K without explicit matrix inversion
        K = np.linalg.solve(S.T, (self.P @ self.H.T).T).T

        self.x = self.x + K @ y
        I_KH = np.eye(8, dtype=np.float64) - K @ self.H
        # Joseph form for numerical stability
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T

        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1

    def get_state(self):
        """Return current estimated bounding box (x1, y1, x2, y2)."""
        return z_to_bbox(self.x)

    def get_centroid(self):
        """Return current estimated centroid (cx, cy) as integer tuple."""
        return (int(round(self.x[0])), int(round(self.x[1])))

    def predict_future(self, frames_ahead=10):
        """Extrapolate centroid position `frames_ahead` steps using KF velocity."""
        pred_cx = int(round(self.x[0] + self.x[4] * self.dt * frames_ahead))
        pred_cy = int(round(self.x[1] + self.x[5] * self.dt * frames_ahead))
        return (pred_cx, pred_cy)
