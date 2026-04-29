import cv2
import numpy as np

def create_synthetic_video(output_path="synthetic_demo.avi", width=640, height=480, fps=30, duration_sec=10):
    # Try XVID as it's very standard for .avi
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        # Fallback to MJPG if XVID fails
        print("XVID failed, trying MJPG...")
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if not out.isOpened():
        print("Error: Could not open VideoWriter.")
        return
    
    # Define objects
    x, y = 100, 100
    vx, vy = 5, 4
    
    x2, y2 = 400, 300
    vx2, vy2 = -4, 6
    
    for i in range(fps * duration_sec):
        # Create a blank white image
        frame = np.ones((height, width, 3), dtype=np.uint8) * 255
        
        # Update positions
        x = (x + vx) % (width - 50)
        y = (y + vy) % (height - 50)
            
        x2 = (x2 + vx2) % (width - 40)
        y2 = (y2 + vy2) % (height - 40)
            
        # Draw objects
        # Yellow circle (for color detection) - BGR format
        cv2.circle(frame, (int(x) + 25, int(y) + 25), 25, (0, 255, 255), -1) 
        
        # Red rectangle
        cv2.rectangle(frame, (int(x2), int(y2)), (int(x2)+40, int(y2)+40), (0, 0, 255), -1)
        
        out.write(frame)
        
    out.release()
    print(f"Synthetic video saved to {output_path}")

if __name__ == "__main__":
    create_synthetic_video()
