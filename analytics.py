import numpy as np
from config import FOCAL_LENGTH, KNOWN_WIDTH_PERSON

def calculate_robotics_data(frame_width, rect, known_width=KNOWN_WIDTH_PERSON):
    """
    Calculates distance and angle for a given detection rectangle.
    """
    (startX, startY, endX, endY) = rect
    pixel_width = endX - startX
    
    if pixel_width <= 0:
        return 0, 0
    
    # Distance estimation (Inverse Square Law simplified)
    # distance = (known_width * focal_length) / pixel_width
    distance = (known_width * FOCAL_LENGTH) / pixel_width
    
    # Angle calculation (horizontal degrees from center)
    centroid_x = (startX + endX) / 2.0
    offset_x = centroid_x - (frame_width / 2.0)
    
    # Assuming approx 60 degree FOV for common webcams
    # offset_x / (frame_width / 2) * (FOV / 2)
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
