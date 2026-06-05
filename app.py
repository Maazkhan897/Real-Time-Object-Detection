"""
app.py
------
Professional Gradio web interface for real-time YOLOv8 detection.
Features:
  - Start/Stop webcam button
  - Live video feed with bounding boxes
  - Side panel with detected objects + confidence scores
  - Adjustable confidence threshold
  - Live FPS counter
"""

import time
import cv2
import gradio as gr
from detector import ObjectDetector

# Initialize detector once at startup (avoids reloading model on every frame)
detector = ObjectDetector(model_path="yolov8s.pt", conf_threshold=0.45)
image_detector = ObjectDetector(model_path="yolov8x.pt", conf_threshold=0.35)


# Shared state for FPS calculation
state = {"prev_time": time.time(), "frame_count": 0, "fps": 0.0}


def process_frame(frame, conf_threshold):
    """
    Called by Gradio for each webcam frame.
    Returns: annotated_frame, detections_table, stats_markdown
    """
    if frame is None:
        return None, [], "**Status:** Waiting for webcam..."
    
    frame = cv2.resize(frame, (320, 240))
    
    

    # Update detector threshold dynamically from slider
    detector.conf_threshold = conf_threshold

    # Gradio gives RGB frames; OpenCV/YOLO works with BGR internally,
    # but YOLO can handle RGB fine — we just need to be consistent on the way back.
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    annotated_bgr, detections = detector.detect(frame_bgr)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    # --- FPS calculation ---
    state["frame_count"] += 1
    elapsed = time.time() - state["prev_time"]
    if elapsed >= 1.0:
        state["fps"] = state["frame_count"] / elapsed
        state["prev_time"] = time.time()
        state["frame_count"] = 0

    # --- Build detections table for the side panel ---
    table_rows = [[d["class"], f"{d['confidence']*100:.1f}%"] for d in detections]

    # --- Build stats markdown ---
    unique_classes = len(set(d["class"] for d in detections))
    stats_md = (
        f"### Live Stats\n"
        f"- **FPS:** {state['fps']:.1f}\n"
        f"- **Objects detected:** {len(detections)}\n"
        f"- **Unique classes:** {unique_classes}\n"
        f"- **Confidence threshold:** {conf_threshold:.2f}"
    )

    return annotated_rgb, table_rows, stats_md


# ---- Custom CSS for a clean, modern look ----
custom_css = """
.gradio-container { font-family: 'Inter', sans-serif; max-width: 1400px !important; }
#title { text-align: center; color: #1e293b; }
#subtitle { text-align: center; color: #64748b; margin-bottom: 1.5rem; }
.gr-button-primary { background: linear-gradient(135deg, #6366f1, #8b5cf6) !important; }
"""

with gr.Blocks(theme=gr.themes.Soft(primary_hue="indigo"), css=custom_css,
               title="YOLOv8 Real-Time Detection") as demo:

    gr.Markdown("# YOLOv8 Real-Time Object Detection", elem_id="title")
    gr.Markdown(
        "Detects 80 object categories using a pre-trained COCO model. "
        "Allow webcam access when prompted.",
        elem_id="subtitle"
    )

    with gr.Row():
        # ---- Left column: video ----
        with gr.Column(scale=2):
            webcam_input = gr.Image(
                sources=["webcam"],
                streaming=True,
                label="Webcam Input",
                height=480,
            )
            output_video = gr.Image(label="Detection Output", height=480)
            conf_slider = gr.Slider(
                minimum=0.1, maximum=0.9, value=0.4, step=0.05,
                label="Confidence Threshold",
                info="Higher = fewer but more confident detections"
            )

        # ---- Right column: stats + detections list ----
        with gr.Column(scale=1):
            stats_display = gr.Markdown("### Live Stats\n*Waiting for webcam...*")
            gr.Markdown("### Detected Objects")
            detections_table = gr.Dataframe(
                headers=["Object", "Confidence"],
                datatype=["str", "str"],
                row_count=10,
                col_count=(2, "fixed"),
                interactive=False,
                wrap=True,
            )
            gr.Markdown(
                "---\n"
                "**Tip:** Move objects in/out of frame to see detections update in real time.\n\n"
                "**Model:** YOLOv8n (nano) — optimized for CPU inference."
            )

    # Stream connection: every frame from the webcam is passed to process_frame
    webcam_input.stream(
        fn=process_frame,
        inputs=[webcam_input, conf_slider],
        outputs=[output_video, detections_table, stats_display],
        stream_every=0.04,
        show_progress="hidden",
    )

    # ---- Image upload section ----
    gr.Markdown("---")
    gr.Markdown("### 🖼️ Or detect objects in a static image")
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(sources=["upload"], label="Upload Image", type="numpy")
            detect_btn = gr.Button("Detect Objects", variant="primary")
        with gr.Column():
            image_output = gr.Image(label="Detection Result")
            image_stats = gr.Markdown("Upload an image and click Detect")

    def detect_static_image(img, conf):
        if img is None:
            return None, "No image uploaded"
        image_detector.conf_threshold = conf
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        annotated, detections = image_detector.detect(img_bgr)
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        result = "\n".join([f"- **{d['class']}** {d['confidence']*100:.1f}%"
                            for d in detections])
        stats = f"### Found {len(detections)} objects:\n{result}"
        return annotated_rgb, stats

    detect_btn.click(
        fn=detect_static_image,
        inputs=[image_input, conf_slider],
        outputs=[image_output, image_stats]
    )


if __name__ == "__main__":
    demo.launch(share=False, server_name="127.0.0.1", server_port=7860)