import os
import time
import cv2
import imutils
import numpy as np
from flask import Flask, render_template, Response, jsonify, request

from config import *
from utils import (draw_fps, draw_mode, draw_count, draw_trajectories, 
                   draw_robotics_hud, draw_status_bar, draw_radar, draw_prediction,
                   draw_tripwire)
from tracker import create_tracker
from detector import ObjectDetector
from demo_video import create_synthetic_video
from analytics import (calculate_robotics_data, select_primary_target, 
                       predict_future_position, check_tripwire)

app = Flask(__name__)

# Global State
class SystemState:
    def __init__(self):
        self.modes = ['DNN', 'MOG2', 'COLOR', 'HOG']
        self.current_mode_idx = 0
        self.auto_lock = True
        self.locked_target_id = None
        self.object_labels = {}
        self.fps = 0.0
        self.tripwire_y = 350 # Default line position
        self.alarm_active = False
        self.breach_dist = None

state = SystemState()

# Initialize Vision Components
tracker = create_tracker(TRACKER_TYPE)
detector = ObjectDetector()

def gen_frames():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened() or not cap.read()[0]:
        if not os.path.exists(SYNTHETIC_VIDEO_PATH):
            create_synthetic_video(SYNTHETIC_VIDEO_PATH)
        cap = cv2.VideoCapture(SYNTHETIC_VIDEO_PATH)
    
    fps_start_time = time.time()
    fps_frames = 0
    
    while True:
        success, frame = cap.read()
        if not success:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
            
        frame = imutils.resize(frame, width=640)
        (h, w) = frame.shape[:2]
        
        # 1. Detection
        rects = []
        labels = []
        current_mode = state.modes[state.current_mode_idx]
        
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
        
        # Map labels
        if current_mode == 'DNN':
            for i, rect in enumerate(rects):
                for obj_id, obj_rect in rect_dict.items():
                    if np.array_equal(rect, obj_rect):
                        state.object_labels[obj_id] = labels[i]
                        break
        else:
            for obj_id in objects.keys():
                if current_mode == 'COLOR': state.object_labels[obj_id] = "TARGET"
                elif current_mode == 'MOG2': state.object_labels[obj_id] = "MOTION"
                elif current_mode == 'HOG': state.object_labels[obj_id] = "PERSON"
        
        # 3. Analytics
        analytics_results = {}
        for obj_id, rect in rect_dict.items():
            kw = KNOWN_WIDTH_PERSON
            if current_mode == 'DNN' and obj_id in state.object_labels:
                if state.object_labels[obj_id] in ['bottle', 'cup', 'bird']: kw = KNOWN_WIDTH_BALL
            
            dist_val, angle_val = calculate_robotics_data(w, rect, kw)
            analytics_results[obj_id] = (dist_val, angle_val)
        
        # 4. Target Locking & Tripwire Check
        state.alarm_active = False
        state.breach_dist = None
        if state.auto_lock:
            state.locked_target_id = select_primary_target(objects, analytics_results)
            
        for obj_id, rect in rect_dict.items():
            if check_tripwire(rect, state.tripwire_y):
                state.alarm_active = True
                state.breach_dist = analytics_results.get(obj_id, (0,0))[0]
                break
        
        # 5. Drawing
        draw_tripwire(frame, state.tripwire_y, state.alarm_active, state.breach_dist)
        
        # 5. Drawing
        draw_trajectories(frame, tracker.history, COLORS)
        for obj_id, centroid in objects.items():
            if obj_id in rect_dict:
                is_locked = (obj_id == state.locked_target_id)
                draw_robotics_hud(frame, obj_id, rect_dict[obj_id], 
                                 analytics_results.get(obj_id, (0,0)), 
                                 is_locked, COLORS[obj_id % len(COLORS)], 
                                 label_text=state.object_labels.get(obj_id))
                
                if hasattr(tracker, "predict_future"):
                    prediction = tracker.predict_future(obj_id, frames_ahead=10)
                else:
                    prediction = predict_future_position(tracker.history[obj_id])
                draw_prediction(frame, centroid, prediction, COLORS[obj_id % len(COLORS)])
        
        draw_radar(frame, analytics_results, state.locked_target_id, COLORS)
        
        # FPS
        fps_frames += 1
        if fps_frames >= 30:
            end_time = time.time()
            state.fps = fps_frames / (end_time - fps_start_time)
            fps_frames = 0
            fps_start_time = time.time()
            
        draw_fps(frame, state.fps)
        draw_mode(frame, current_mode)
        draw_count(frame, len(objects))
        
        status = f"System Optimal | Auto-Lock: {'ON' if state.auto_lock else 'OFF'}"
        if state.locked_target_id is not None:
            status += f" | TRACKING ID {state.locked_target_id}"
        draw_status_bar(frame, status)
        
        # Encode as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/switch_mode', methods=['POST'])
def switch_mode():
    state.current_mode_idx = (state.current_mode_idx + 1) % len(state.modes)
    return jsonify(mode=state.modes[state.current_mode_idx])

@app.route('/toggle_lock', methods=['POST'])
def toggle_lock():
    state.auto_lock = not state.auto_lock
    if not state.auto_lock: state.locked_target_id = None
    return jsonify(auto_lock=state.auto_lock)

@app.route('/status')
def status():
    return jsonify(
        mode=state.modes[state.current_mode_idx],
        auto_lock=state.auto_lock,
        fps=round(state.fps, 1),
        target_id=state.locked_target_id
    )

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
