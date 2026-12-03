import os
import warnings
import cv2
import numpy as np
from config import FOCAL_LENGTH, KNOWN_WIDTH_PERSON

CALIBRATION_PATH = "calibration.yaml"
_CALIB_CACHE = None
_WARNED_NO_CALIB = False


def load_calibration(path=CALIBRATION_PATH):
    """Load camera_matrix and dist_coeffs from calibration.yaml if present."""
    global _CALIB_CACHE, _WARNED_NO_CALIB
    if path == CALIBRATION_PATH and _CALIB_CACHE is not None:
        return _CALIB_CACHE

    if not os.path.exists(path):
        if not _WARNED_NO_CALIB:
            warnings.warn(
                f"Calibration file '{path}' not found; falling back to hardcoded "
                f"FOCAL_LENGTH={FOCAL_LENGTH} and 60-deg FOV assumption.",
                RuntimeWarning,
                stacklevel=2,
            )
            _WARNED_NO_CALIB = True
        return None, None

    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    K = fs.getNode("camera_matrix").mat()
    dist = fs.getNode("dist_coeffs").mat()
    fs.release()
    if K is None or dist is None:
        return None, None

    if path == CALIBRATION_PATH:
        _CALIB_CACHE = (K, dist)
    return K, dist


def calculate_robotics_data(frame_width, rect, known_width=KNOWN_WIDTH_PERSON, calibration=None):
    """
    Calculates distance (m) and horizontal bearing angle (deg) for a bounding box.
    Uses calibrated intrinsics (fx, cx) and undistortion when available.
    """
    (startX, startY, endX, endY) = rect
    if endX - startX <= 0:
        return 0.0, 0.0

    K, dist = calibration if calibration is not None else load_calibration()
    cy = (startY + endY) / 2.0

    if K is not None and dist is not None:
        pts = np.array(
            [[[float(startX), cy]], [[float(endX), cy]], [[(startX + endX) / 2.0, cy]]],
            dtype=np.float64,
        )
        undist = cv2.undistortPoints(pts, K, dist, P=K).reshape(-1, 2)
        pixel_width = abs(undist[1, 0] - undist[0, 0])
        if pixel_width <= 0:
            return 0.0, 0.0
        fx = float(K[0, 0])
        cx_principal = float(K[0, 2])
        distance = (known_width * fx) / pixel_width
        angle = float(np.degrees(np.arctan2(undist[2, 0] - cx_principal, fx)))
        return round(distance, 2), round(angle, 1)

    pixel_width = endX - startX
    distance = (known_width * FOCAL_LENGTH) / pixel_width
    centroid_x = (startX + endX) / 2.0
    offset_x = centroid_x - (frame_width / 2.0)
    angle = (offset_x / (frame_width / 2.0)) * 30.0
    return round(distance, 2), round(angle, 1)

def select_primary_target(objects, analytics_data):
    """
    Selects the 'best' target to lock onto.
    Priority: Closest distance + Most central angle.
    """
    if not objects:
        return None
    
    best_target_id = None
    min_score = float('inf')
    
    for obj_id in objects.keys():
        if obj_id not in analytics_data:
            continue
            
        dist_val, angle_val = analytics_data[obj_id]
        
        # Heuristic score: Distance is primary, angle is secondary
        # Normalize distance and angle impact
        score = (dist_val * 10) + abs(angle_val)
        
        if score < min_score:
            min_score = score
            best_target_id = obj_id
            
    return best_target_id

def predict_future_position(history, frames_ahead=10):
    """
    Predicts the future position of an object based on its recent velocity.
    """
    if len(history) < 5:
        return None
        
    # Calculate average velocity from the last few points
    pts = list(history)
    dx = (pts[-1][0] - pts[-5][0]) / 4.0
    dy = (pts[-1][1] - pts[-5][1]) / 4.0
    
    # Predict future position
    pred_x = int(pts[-1][0] + (dx * frames_ahead))
    pred_y = int(pts[-1][1] + (dy * frames_ahead))
    
    return (pred_x, pred_y)

def check_tripwire(rect, line_y):
    """
    Checks if the bottom of the bounding box has crossed the tripwire line.
    """
    (startX, startY, endX, endY) = rect
    # We use the bottom of the box (endY) to see if they stepped over the line
    return endY > line_y
