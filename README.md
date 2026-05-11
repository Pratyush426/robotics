<div align="center">
  <h1>🤖 Robotic Vision System</h1>
  <p><strong>Advanced Computer Vision Pipeline for Autonomous Decision-Making, Tracking, and Targeting</strong></p>
</div>

---

## 🚀 Overview

The **Robotic Vision System** is a sophisticated multi-modal object detection, tracking, and targeting platform designed for autonomous robotics applications. It integrates computer vision, motion tracking, predictive analytics, and robotic control interfaces to provide real-time autonomous decision-making capabilities. 

Built as a robust, production-ready application using **OpenCV** and **Flask**, the system handles missing dependencies gracefully, supports multiple detection algorithms, and features a fallback mechanism to synthetic video streams if a physical camera is unavailable.

---

## ✨ Key Features

- **Multi-Modal Real-Time Detection:** Supports Deep Neural Networks (DNN), Background Subtraction (MOG2), HOG Pedestrian detection, and Color masking.
- **Persistent Centroid Tracking:** Assigns unique IDs and tracks objects across frames using the Hungarian algorithm.
- **Robotics Analytics Engine:** Calculates distance, angular offset, and predicts future trajectories.
- **Security & Targeting:** Autonomous target lock prioritization and configurable tripwire security perimeters.
- **Head-Up Display (HUD):** Live visualization of FPS, active detection mode, bounding boxes, radar overlays, and trajectory trails.
- **Web Dashboard:** Real-time video streaming and system control via a Flask-based web interface.

---

## 🧠 Core Algorithms

The detection pipeline runs multiple algorithms in parallel to understand the scene context.

### 1. DNN Detection (MobileNet-SSD)
Uses a pre-trained Deep Neural Network to classify and localize 21 different object classes.
- **Mechanism:** Resizes frames to 300x300, normalizes, and passes through the MobileNet-SSD architecture.
- **Advantage:** Provides semantic understanding of the scene (e.g., distinguishing a person from a car) with high accuracy and low latency suitable for edge devices.

### 2. Background Subtraction (MOG2)
Detects motion by modeling each pixel as a mixture of Gaussian distributions.
- **Mechanism:** Adaptively learns the background over time and extracts foreground moving objects.
- **Advantage:** Highly robust to lighting changes and requires no pre-training. Ideal for motion-triggered alarms.

### 3. HOG Pedestrian Detection
Utilizes Histograms of Oriented Gradients coupled with a Linear SVM classifier.
- **Mechanism:** Computes image gradients over a sliding window pyramid to identify human shapes based on edge patterns.
- **Advantage:** Reliable classification for upright pedestrians without requiring heavy GPU compute.

### 4. Color-Based Detection (HSV Masking)
Isolates and tracks objects of specific colors (e.g., yellow targets).
- **Mechanism:** Converts the BGR image to the HSV color space, masks specific ranges, and extracts contours.
- **Advantage:** Minimal processing overhead; extremely effective for tracking visually distinct markers.

### 5. Centroid Tracking (Hungarian Algorithm)
Maintains consistent IDs for detected objects across sequential frames.
- **Mechanism:** Computes the Euclidean distance between bounding box centroids of existing objects and new detections. Uses the Hungarian algorithm for optimal distance minimization assignment.
- **Features:** Includes a `maxDisappeared` threshold to handle temporary occlusions without dropping the track ID.

---

## 📐 Robotics-Centric Analytics Engine

Designed specifically for robotic integration, this layer translates visual data into physical actionable metrics.

- **Distance Estimation:** Uses an inverse square law perspective model. By knowing the camera's focal length and estimating object width, it calculates the depth distance to the target (e.g., collision avoidance).
- **Angular Position Calculation:** Localizes objects in a 3D spherical coordinate system relative to the robot's center frame, outputting degrees for precise pan/tilt servoing.
- **Velocity & Future Prediction:** Maintains a deque of historical centroids to calculate linear velocity, predicting an object's future position to allow for intercept maneuvers or advanced aiming.
- **Target Selection:** Employs a heuristic scoring system `(distance × 10 + |angle|)` to autonomously prioritize the most immediate threat or the easiest target to track.
- **Tripwire Security:** Monitors a configurable horizontal pixel boundary. Any tracked object crossing this perimeter triggers an autonomous security breach alarm.

---

## 🏗️ Backend Architecture

The system operates on a layered architecture ensuring low latency and modularity.

### Data Flow Pipeline

1. **Sensor Layer:** Acquires frames via physical webcam (`/dev/video`) or falls back to synthetic video generation.
2. **Detection Layer:** Raw frames are fed into the active detector mode (DNN, MOG2, HOG, Color).
3. **Tracking Layer:** Bounding boxes are processed by the Centroid Tracker to map persistent Object IDs.
4. **Analytics Layer:** Object metadata is passed to calculate robotics metrics (distance, angle, trajectory).
5. **Rendering & API Layer:** The annotated frame with HUD elements is JPEG-encoded and streamed via a **Flask** multipart HTTP stream to the client interface.

### Module Dependency Graph

- `main.py` / `app.py`: Application entry points, Flask server initialization.
- `detector.py`: Encapsulates all OpenCV detection logic (`ObjectDetector`).
- `tracker.py`: Implements the `CentroidTracker` using `scipy.spatial.distance`.
- `analytics.py`: Contains pure robotics math functions (distance, angles, prediction).
- `utils.py`: Handles all OpenCV drawing operations for the HUD and overlays.
- `demo_video.py`: Fallback synthetic video generator.
- `config.py`: Global constants and tuning parameters.

---

## 🛠️ Installation & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/your-repo/robotic-vision-system.git
cd robotic-vision-system
```

### 2. Run the Application
The system will automatically install required dependencies (e.g., `opencv-contrib-python`, `scipy`, `Flask`) on its first run if they are missing.

**To run the local desktop window mode:**
```bash
python main.py
```

**To run the web streaming server:**
```bash
python app.py
```
*Navigate to `http://127.0.0.1:5000` in your browser.*

### 3. Controls (Desktop Mode)
- `m` : Switch detection mode (cycles through DNN, COLOR, MOG2, HOG)
- `s` : Save a screenshot of the current frame
- `q` : Quit the application

---

<div align="center">
  <p><i>Engineered for the next generation of autonomous robotic vision.</i></p>
</div>
