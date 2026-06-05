"""
main.py
-------
Standalone OpenCV webcam app. Press 'q' to quit, 's' to save a screenshot.
Shows live FPS counter in the top-left corner.
"""

import time
import cv2
from detector import ObjectDetector


def run_webcam(camera_index: int = 0):
    detector = ObjectDetector(model_path="yolov8s.pt", conf_threshold=0.45)


    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam. Try a different camera_index (1, 2, ...).")
        return

    # Lower resolution = faster inference. 640x480 is a good CPU-friendly default.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("[INFO] Starting webcam. Press 'q' to quit, 's' to save a screenshot.")

    prev_time = time.time()
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to read frame.")
            break

        # Run detection
        annotated, detections = detector.detect(frame)

        # Calculate FPS (smoothed over 1 second)
        frame_count += 1
        elapsed = time.time() - prev_time
        if elapsed >= 1.0:
            fps = frame_count / elapsed
            prev_time = time.time()
            frame_count = 0
        else:
            fps = frame_count / elapsed if elapsed > 0 else 0

        # Overlay FPS and object count
        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(annotated, f"Objects: {len(detections)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("YOLOv8 Real-Time Detection — Press 'q' to quit", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            filename = f"outputs/screenshot_{int(time.time())}.jpg"
            cv2.imwrite(filename, annotated)
            print(f"[INFO] Saved {filename}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam(camera_index=0)