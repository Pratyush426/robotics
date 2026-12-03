# Configuration settings for the object detection project
WINDOW_NAME = "Real-Time Object Detection & Tracking"
FPS_UPDATE_FRAMES = 30 # Number of frames to average FPS over

# Tracking
TRACKER_TYPE = "kalman_hungarian"  # Options: "kalman_hungarian", "hungarian", "centroid"
MAX_DISAPPEARED = 50
MAX_DISTANCE = 50
KF_MAX_AGE = 30
KF_MIN_HITS = 3
IOU_THRESHOLD = 0.3

# Kalman Filter (Constant-Velocity Model: state=[cx, cy, w, h, vx, vy, vw, vh], meas=[cx, cy, w, h])
# F = [[I4, dt*I4], [0, I4]], H = [I4, 0]
# Q chosen to allow moderate acceleration in position (1.0 px^2) and velocity (0.5 px^2/frame^2)
# while keeping box size velocity (vw, vh) tightly regularized (0.01) to avoid jittery scaling.
# R chosen to reflect MobileNet-SSD bounding-box measurement noise (~4 px std in pos, ~6 px in size).
KF_DT = 1.0
KF_Q_DIAG = [1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.01, 0.01]
KF_R_DIAG = [16.0, 16.0, 36.0, 36.0]
KF_P0_DIAG = [10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 25.0, 25.0]

# Colors for bounding boxes (B, G, R)
COLORS = [
    (255, 0, 0),    # Blue
    (0, 255, 0),    # Green
    (0, 0, 255),    # Red
    (255, 255, 0),  # Cyan
    (255, 0, 255),  # Magenta
    (0, 255, 255),  # Yellow
    (255, 128, 0),  # Orange
    (128, 0, 255),  # Purple
    (0, 128, 255)   # Light Blue
]

SYNTHETIC_VIDEO_PATH = "synthetic_demo.avi"

# DNN Model (MobileNet SSD)
DNN_PROTOTXT = "models/deploy.prototxt"
DNN_MODEL = "models/mobilenet_iter_73000.caffemodel"
DNN_CONFIDENCE = 0.5
DNN_CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
               "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
               "dog", "horse", "motorbike", "person", "pottedplant", "sheep",
               "sofa", "train", "tvmonitor"]

# Robotics Analytics
FOCAL_LENGTH = 615 # Approximate for 640x480 webcam
KNOWN_WIDTH_PERSON = 0.5 # meters (average shoulder width)
KNOWN_WIDTH_BALL = 0.2 # meters

# UI Tracking
TRAJECTORY_HISTORY = 30
