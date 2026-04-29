# Real-Time Vision-Based Object Detection and Tracking

## Objective
This project implements a complete end-to-end computer vision system for real-time object detection and multi-object tracking. It is built as a robust, production-ready application using OpenCV and Python. The system handles missing dependencies gracefully, supports multiple detection algorithms, and falls back to a synthetic video stream if a webcam is unavailable.

## Features
- **Real-Time Detection:** Supports Color-based detection, Background Subtraction (MOG2), and HOG Pedestrian detection.
- **Multi-Object Tracking:** Assigns unique IDs to detected objects and tracks them across frames using a centroid tracking algorithm.
- **Auto-Dependency Installation:** Checks for and installs necessary packages (`opencv-python`, `numpy`, `scipy`, `imutils`, etc.) on the first run.
- **Fallback Mechanism:** Automatically uses webcam (index 0). If it fails or is not found, generates and plays a synthetic demo video to ensure it runs anywhere.
- **Interactive Controls:** Switch modes on the fly, save screenshots, and exit via keyboard shortcuts.
- **Live Overlays:** Displays real-time FPS, active detection mode, total object count, and color-coded bounding boxes.

## How to Run
Simply execute the `main.py` file:
```bash
python main.py
```
The script will install dependencies if needed, try to open the webcam, and fall back to generating a synthetic video if the webcam is not available.

## Controls
- `m` : Switch detection mode (cycles through COLOR, MOG2, HOG)
- `s` : Save a screenshot of the current frame
- `q` : Quit the application

## Dependencies
- `opencv-python`
- `opencv-contrib-python`
- `numpy`
- `imutils`
- `scipy`

Dependencies are listed in `requirements.txt` and automatically installed via the script if missing.

## Algorithms Used
1. **Background Subtraction (MOG2):** Uses a Gaussian Mixture-based Background/Foreground Segmentation Algorithm to detect moving objects by analyzing variations over time.
2. **Color Detection (HSV):** Converts the image to the HSV color space to mask and track objects matching specific color thresholds (e.g., yellow shapes).
3. **HOG Pedestrian Detection:** Computes Histograms of Oriented Gradients to identify and bound humans based on edge patterns and structures.
4. **Centroid Tracking:** Calculates Euclidean distance between the center points of bounding boxes in consecutive frames to associate objects over time and maintain consistent IDs.
