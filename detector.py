import cv2
import numpy as np
import os
import requests
from config import *

class ObjectDetector:
    def __init__(self):
        # MOG2 Background Subtractor
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)
        
        # HOG Pedestrian Detector
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        # DNN Model Initialization
        self._ensure_models_exist()
        self.net = cv2.dnn.readNetFromCaffe(DNN_PROTOTXT, DNN_MODEL)

    def _ensure_models_exist(self):
        if not os.path.exists("models"):
            os.makedirs("models")
        
        urls = {
            DNN_PROTOTXT: "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt",
            DNN_MODEL: "https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel"
        }
        
        for path, url in urls.items():
            if not os.path.exists(path):
                print(f"Downloading {path}...")
                response = requests.get(url, stream=True)
                with open(path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                print("Done.")

    def detect_color(self, frame, lower_color=np.array([20, 100, 100]), upper_color=np.array([40, 255, 255])):
        # Yellow color detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower_color, upper_color)
        
        # Morphological operations to reduce noise
        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)
        
        contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        rects = []
        for c in contours:
            if cv2.contourArea(c) > 500:
                (x, y, w, h) = cv2.boundingRect(c)
                rects.append((x, y, x + w, y + h))
                
        return rects

    def detect_mog2(self, frame):
        fg_mask = self.bg_subtractor.apply(frame)
        
        # Threshold and morphology
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        fg_mask = cv2.erode(fg_mask, None, iterations=2)
        fg_mask = cv2.dilate(fg_mask, None, iterations=2)
        
        contours, _ = cv2.findContours(fg_mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        rects = []
        for c in contours:
            if cv2.contourArea(c) > 1000:
                (x, y, w, h) = cv2.boundingRect(c)
                rects.append((x, y, x + w, y + h))
                
        return rects

    def detect_hog(self, frame):
        rects, weights = self.hog.detectMultiScale(frame, winStride=(4, 4), padding=(8, 8), scale=1.05)
        
        final_rects = []
        for (x, y, w, h) in rects:
            final_rects.append((x, y, x + w, y + h))
            
        return final_rects

    def detect_dnn(self, frame):
        (h, w) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
        
        self.net.setInput(blob)
        detections = self.net.forward()
        
        rects = []
        labels = []
        
        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > DNN_CONFIDENCE:
                idx = int(detections[0, 0, i, 1])
                label = DNN_CLASSES[idx]
                
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                
                rects.append((startX, startY, endX, endY))
                labels.append(label)
                
        return rects, labels
