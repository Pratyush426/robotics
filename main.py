import os
import sys
import time
import argparse
import cv2
import imutils
import numpy as np

# Auto-install dependencies
try:
    import requests
    import scipy
except ImportError:
    print("Missing dependencies detected. Installing...")
    os.system(f"{sys.executable} -m pip install --user -r requirements.txt")
    import requests
    import scipy

from config import *
from utils import (draw_fps, draw_mode, draw_count, draw_trajectories, 
                   draw_robotics_hud, draw_status_bar, draw_radar, draw_prediction)
from tracker import create_tracker
from detector import ObjectDetector
from demo_video import create_synthetic_video
from analytics import calculate_robotics_data, select_primary_target, predict_future_position

def main():
    parser = argparse.ArgumentParser(description="Real-Time Object Detection & Tracking")
    parser.add_argument(
        "--tracker",
        choices=["kalman_hungarian", "hungarian", "centroid"],
        default=TRACKER_TYPE,
        help="Tracker backend to use (default: %(default)s)",
    )
    args = parser.parse_args()

    print(f"Initializing Robotic Vision System (tracker={args.tracker})...")

    # Initialize components
    tracker = create_tracker(args.tracker)
    detector = ObjectDetector()
    
    # Try webcam
    print("Connecting to sensor array (Webcam)...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened() or not cap.read()[0]:
        print("Sensor not found. Activating synthetic simulation environment...")
        if not os.path.exists(SYNTHETIC_VIDEO_PATH):
            create_synthetic_video(SYNTHETIC_VIDEO_PATH)
        cap = cv2.VideoCapture(SYNTHETIC_VIDEO_PATH)
        if not cap.isOpened():
            print("CRITICAL ERROR: No video source available.")
            return
            
    modes = ['DNN', 'MOG2', 'COLOR', 'HOG']
    current_mode_idx = 0 # Default to DNN
    
    fps_start_time = time.time()
    fps_frames = 0
    fps = 0.0
    
    locked_target_id = None
    auto_lock = True
    object_labels = {} # Stores last known label for each object ID
    
    print("ROBOTIC INTERFACE READY")
    print("Controls:")
    print("  'q' - Shutdown")
    print("  'm' - Cycle Vision Mode")
    print("  'l' - Toggle Auto-Lock")
    print("  's' - Log Image Data")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
                    
            frame = imutils.resize(frame, width=600)
            (h, w) = frame.shape[:2]
            
            # 1. Detection
            rects = []
            labels = []
            current_mode = modes[current_mode_idx]
            
            if current_mode == 'DNN':
                rects, labels = detector.detect_dnn(frame)
            elif current_mode == 'COLOR':
                rects = detector.detect_color(frame)
            elif current_mode == 'MOG2':
                rects = detector.detect_mog2(frame)
            elif current_mode == 'HOG':
                rects = detector.detect_hog(frame)
                
            # 2. Tracking
            objects, rect_dict = tracker.update(rects)
            
            # Map labels to object IDs
            if current_mode == 'DNN':
                for i, rect in enumerate(rects):
                    # Find which object ID this rect corresponds to
                    for obj_id, obj_rect in rect_dict.items():
                        if np.array_equal(rect, obj_rect):
                            object_labels[obj_id] = labels[i]
                            break
            else:
                # Clear labels for other modes or set generic
                for obj_id in objects.keys():
                    if current_mode == 'COLOR': object_labels[obj_id] = "TARGET"
                    elif current_mode == 'MOG2': object_labels[obj_id] = "MOTION"
                    elif current_mode == 'HOG': object_labels[obj_id] = "PERSON"
            
            # 3. Analytics
            analytics_results = {}
            for obj_id, rect in rect_dict.items():
                # Determine known width based on label if DNN, else default
                kw = KNOWN_WIDTH_PERSON
                if current_mode == 'DNN' and obj_id < len(labels):
                    label = labels[obj_id]
                    if label in ['bottle', 'cup', 'bird']: kw = KNOWN_WIDTH_BALL
                
                dist_val, angle_val = calculate_robotics_data(w, rect, kw)
                analytics_results[obj_id] = (dist_val, angle_val)
            
            # 4. Target Locking
            if auto_lock:
                locked_target_id = select_primary_target(objects, analytics_results)
            
            # 5. Drawing (UI Layer)
            draw_trajectories(frame, tracker.history, COLORS)
            
            for obj_id, centroid in objects.items():
                if obj_id in rect_dict:
                    is_locked = (obj_id == locked_target_id)
                    color = COLORS[obj_id % len(COLORS)]
                    draw_robotics_hud(frame, obj_id, rect_dict[obj_id], 
                                     analytics_results.get(obj_id, (0,0)), 
                                     is_locked, color, 
                                     label_text=object_labels.get(obj_id))
                    
                    # 6. Path Prediction
                    if hasattr(tracker, "predict_future"):
                        prediction = tracker.predict_future(obj_id, frames_ahead=10)
                    else:
                        prediction = predict_future_position(tracker.history[obj_id])
                    draw_prediction(frame, centroid, prediction, color)
            
            # Draw Mini-Radar
            draw_radar(frame, analytics_results, locked_target_id, COLORS)
            
            # FPS Calculation
            fps_frames += 1
            if fps_frames >= FPS_UPDATE_FRAMES:
                fps_end_time = time.time()
                fps = fps_frames / (fps_end_time - fps_start_time)
                fps_frames = 0
                fps_start_time = time.time()
                
            # Global HUD
            draw_fps(frame, fps)
            draw_mode(frame, current_mode)
            draw_count(frame, len(objects))
            
            status = f"System Optimal | Auto-Lock: {'ON' if auto_lock else 'OFF'}"
            if locked_target_id is not None:
                status += f" | TRACKING ID {locked_target_id}"
            draw_status_bar(frame, status)
            
            cv2.imshow(WINDOW_NAME, frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('m'):
                current_mode_idx = (current_mode_idx + 1) % len(modes)
                locked_target_id = None
            elif key == ord('l'):
                auto_lock = not auto_lock
                if not auto_lock: locked_target_id = None
            elif key == ord('s'):
                cv2.imwrite(f"robot_log_{int(time.time())}.jpg", frame)
                
    except Exception as e:
        print(f"ANOMALY DETECTED: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("System shutdown complete.")

if __name__ == "__main__":
    main()
