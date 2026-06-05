"""
image_detect.py
---------------
Detect objects in a single image file and save the result.
Run: python src/image_detect.py
"""

import cv2
import sys
import os
from detector import ObjectDetector

def detect_image(image_path: str):
    # Check file exists
    if not os.path.exists(image_path):
        print(f"[ERROR] Image not found: {image_path}")
        return

    # Load image
    frame = cv2.imread(image_path)
    if frame is None:
        print("[ERROR] Could not read image. Check the file format.")
        return

    # Run detection
    detector = ObjectDetector(model_path="yolov8x.pt", conf_threshold=0.35)
    annotated, detections = detector.detect(frame)

    # Print results
    print(f"\n[INFO] Detected {len(detections)} objects:")
    for d in detections:
        print(f"  - {d['class']} ({d['confidence']*100:.1f}%)")

    # Save output
    filename = os.path.basename(image_path)
    output_path = f"outputs/result_{filename}"
    cv2.imwrite(output_path, annotated)
    print(f"\n[INFO] Saved result to: {output_path}")

    # Show window
    cv2.imshow("Detection Result - Press any key to close", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Pass image path as argument OR hardcode a path below
    if len(sys.argv) > 1:
        detect_image(sys.argv[1])
    else:
        # Change this to your image path:
        detect_image("test.jpg")