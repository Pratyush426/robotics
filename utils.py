import cv2
import numpy as np

def draw_fps(frame, fps):
    cv2.putText(frame, f"SYS_FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

def draw_mode(frame, mode_name):
    cv2.putText(frame, f"MODE: {mode_name}", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

def draw_count(frame, count):
    cv2.putText(frame, f"TARGETS: {count}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

def draw_trajectories(frame, history, colors):
    for obj_id, pts in history.items():
        color = colors[obj_id % len(colors)]
        for i in range(1, len(pts)):
            if pts[i - 1] is None or pts[i] is None:
                continue
            thickness = int(np.sqrt(30 / float(i + 1)) * 2.5)
            cv2.line(frame, tuple(pts[i - 1]), tuple(pts[i]), color, thickness)

def draw_prediction(frame, current_pos, predicted_pos, color):
    if predicted_pos:
        cv2.line(frame, tuple(current_pos), tuple(predicted_pos), color, 1, cv2.LINE_AA)
        cv2.circle(frame, tuple(predicted_pos), 3, color, 1)
        cv2.putText(frame, "PREDICTED", (predicted_pos[0] + 5, predicted_pos[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)

def draw_robotics_hud(frame, obj_id, rect, analytics, is_locked, color, label_text=None):
    (startX, startY, endX, endY) = rect
    dist_val, angle_val = analytics
    
    # Draw basic box
    cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
    
    # Draw Label/Data
    if label_text:
        display_text = f"{label_text.upper()} | ID {obj_id} | {dist_val}m"
    else:
        display_text = f"ID {obj_id} | {dist_val}m | {angle_val}deg"
        
    y = startY - 10 if startY - 10 > 10 else startY + 10
    
    # Background for text
    (tw, th), _ = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
    cv2.rectangle(frame, (startX, y - th - 2), (startX + tw, y + 2), color, -1)
    cv2.putText(frame, display_text, (startX, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    if is_locked:
        # Draw target lock crosshair
        size = 20
        cx, cy = (startX + endX) // 2, (startY + endY) // 2
        cv2.line(frame, (cx - size, cy), (cx + size, cy), (0, 0, 255), 2)
        cv2.line(frame, (cx, cy - size), (cx, cy + size), (0, 0, 255), 2)
        cv2.circle(frame, (cx, cy), size // 2, (0, 0, 255), 2)
        cv2.putText(frame, "TARGET_LOCKED", (startX, endY + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

def draw_status_bar(frame, status_text):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 30), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, f"STATUS: {status_text}", (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

def draw_tripwire(frame, line_y, is_triggered, breach_dist=None):
    h, w = frame.shape[:2]
    color = (0, 0, 255) if is_triggered else (0, 255, 0)
    thickness = 2 if is_triggered else 1
    
    # Draw "Laser" line
    cv2.line(frame, (0, line_y), (w, line_y), color, thickness)
    
    # Draw label
    label = "SECURITY PERIMETER"
    cv2.putText(frame, label, (10, line_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                
    if is_triggered:
        # Overlay a red flash on the edges
        cv2.rectangle(frame, (0,0), (w,h), (0,0,255), 10)
        msg = f"!!! SECURITY BREACH AT {breach_dist}m !!!" if breach_dist else "!!! SECURITY BREACH !!!"
        cv2.putText(frame, msg, (w//2 - 220, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

def draw_radar(frame, analytics_results, locked_id, colors):
    h, w = frame.shape[:2]
    radar_size = 150
    radar_x, radar_y = w - radar_size - 10, 10
    
    # Create semi-transparent radar background
    overlay = frame.copy()
    cv2.rectangle(overlay, (radar_x, radar_y), (radar_x + radar_size, radar_y + radar_size), (40, 40, 40), -1)
    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
    
    # Draw radar grid
    center = (radar_x + radar_size // 2, radar_y + radar_size - 10)
    cv2.circle(frame, center, radar_size // 2, (100, 100, 100), 1)
    cv2.circle(frame, center, radar_size // 4, (70, 70, 70), 1)
    
    # Draw FOV lines
    cv2.line(frame, center, (radar_x + 10, radar_y + 10), (70, 70, 70), 1)
    cv2.line(frame, center, (radar_x + radar_size - 10, radar_y + 10), (70, 70, 70), 1)

    # Plot objects
    for obj_id, (dist, angle) in analytics_results.items():
        # Map distance to pixels (max 5 meters)
        r = (dist / 5.0) * (radar_size // 2)
        r = min(r, radar_size // 2)
        
        # Convert polar to cartesian
        # angle is degrees from center (0 is up)
        rad = np.deg2rad(angle - 90) # Adjust for top-down orientation
        px = int(center[0] + r * np.cos(rad))
        py = int(center[1] + r * np.sin(rad))
        
        color = colors[obj_id % len(colors)]
        if obj_id == locked_id:
            cv2.circle(frame, (px, py), 5, (0, 0, 255), -1)
            cv2.circle(frame, (px, py), 8, (0, 0, 255), 1)
        else:
            cv2.circle(frame, (px, py), 3, color, -1)
            
    cv2.putText(frame, "RADAR (5m)", (radar_x + 5, radar_y + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
