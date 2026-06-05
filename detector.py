"""
detector.py
-----------
Reusable YOLOv8 detector class. Separating detection logic from the UI lets us
use the same detector for both the OpenCV app (main.py) and the Gradio app (app.py).
"""

import cv2
import numpy as np
from ultralytics import YOLO


class ObjectDetector:
    """Wraps a YOLOv8 model and handles per-frame inference + drawing."""

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.4):
        """
        Args:
            model_path: Path to YOLOv8 weights. 'yolov8n.pt' auto-downloads on first run.
                        Variants (smallest -> largest): n, s, m, l, x. 'n' = nano, fastest on CPU.
            conf_threshold: Minimum confidence (0-1) to display a detection.
        """
        print(f"[INFO] Loading YOLOv8 model: {model_path} ...")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        # Class names come from COCO (80 classes total — well above the 15 required)
        self.class_names = self.model.names
        # Pre-generate a stable color per class so the same object always has the same box color
        np.random.seed(42)
        self.colors = np.random.randint(0, 255, size=(len(self.class_names), 3), dtype=np.uint8)
        print(f"[INFO] Model loaded. {len(self.class_names)} classes available.")

    def detect(self, frame: np.ndarray):
        """
        Run inference on a single BGR frame.

        Returns:
            annotated_frame: frame with bounding boxes + labels drawn
            detections: list of dicts [{'class': str, 'confidence': float, 'bbox': [x1,y1,x2,y2]}]
        """
        # verbose=False keeps the console clean; conf filters out weak detections at the model level
        results = self.model(frame, conf=self.conf_threshold, verbose=False)

        detections = []
        annotated = frame.copy()

        # results is a list (one per image); we passed one frame so we take [0]
        for box in results[0].boxes:
            # Extract coordinates, class id, confidence
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = self.class_names[cls_id]
            color = tuple(int(c) for c in self.colors[cls_id])

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Draw filled label background for readability
            text = f"{label} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(annotated, text, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            detections.append({
                "class": label,
                "confidence": round(conf, 3),
                "bbox": [x1, y1, x2, y2],
            })

        return annotated, detections