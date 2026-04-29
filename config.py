# Configuration settings for the object detection project
WINDOW_NAME = "Real-Time Object Detection & Tracking"
FPS_UPDATE_FRAMES = 30 # Number of frames to average FPS over

# Tracking
MAX_DISAPPEARED = 50
MAX_DISTANCE = 50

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
