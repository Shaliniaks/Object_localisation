# -*- coding: utf-8 -*-
"""
Created on Mon Oct 27 13:52:30 2025 

@author: ssi05
"""

import os
# -----------------------------
# Fix OpenMP warning on Windows
# -----------------------------
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

# -----------------------------
# Load YOLOv8 model
# -----------------------------
# You can try yolov8l.pt or yolov8x.pt for better detection
model = YOLO('yolov8n.pt')
model.eval()

# -----------------------------
# Load image
# -----------------------------
img_path = r'C:\Users\ssi05\image.jpg'  # Windows path
img = cv2.imread(img_path)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# -----------------------------
# Run YOLO prediction with robust settings
# -----------------------------
results = model(
    img_path,
    conf=0.2,      # lower confidence threshold to catch more objects
    iou=0.3,       # lower NMS threshold to keep overlapping boxes
    imgsz=1024,    # larger image size for better small-object detection
    augment=True   # test-time augmentation (flips, scales)
)

# -----------------------------
# Draw bounding boxes
# -----------------------------
img_copy = img_rgb.copy()
for r in results:
    boxes = r.boxes  # Boxes object
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        # Draw rectangle
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), (255, 0, 0), 2)
        # Draw confidence
        cv2.putText(img_copy, f'{conf:.2f}', (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

# -----------------------------
# Show the image
# -----------------------------
plt.figure(figsize=(12, 12))
plt.imshow(img_copy)
plt.axis('off')
plt.show()
