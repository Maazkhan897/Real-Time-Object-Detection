# 🎯 Real-Time Object Detection with YOLOv8

A complete real-time multi-class object detection system built using YOLOv8 and Python. Detects **80 COCO object categories** from a live webcam stream at **15–20 FPS on CPU** — no GPU required. Features both an OpenCV desktop interface and a Gradio web frontend.

---

## 📌 Project Overview

This project addresses real-time multi-class object detection from a live webcam stream, running entirely on a standard CPU. The system simultaneously detects and localizes multiple objects, drawing bounding boxes with class labels and confidence scores on every frame.

**Project requirements vs. achieved results:**

| Requirement | Target | Achieved |
|-------------|--------|----------|
| Object categories | ≥ 15 | **80 (COCO)** — 433% of requirement |
| Frame rate on CPU | > 15 FPS | **15–20 FPS** |
| Hardware | CPU only | AMD Ryzen 5 PRO, no GPU |

---

## ✨ Features

- 🎥 **Live webcam detection** via OpenCV with real-time FPS counter
- 🌐 **Gradio web interface** accessible in the browser at `localhost:7860`
- 🖼️ **Static image detection** using the high-accuracy YOLOv8x model
- 📊 **Detected objects table** with class names and confidence scores
- 🎚️ **Adjustable confidence threshold** slider in the Gradio UI
- 💾 **Screenshot saving** (press `S` in the OpenCV window)
- 🔁 **Dual-model strategy** — YOLOv8n for speed, YOLOv8x for accuracy

---

## 🛠️ Tech Stack

| Technology | Version | Role |
|-----------|---------|------|
| Python | 3.11+ | Primary programming language |
| Ultralytics YOLOv8 | 8.4.51 | Object detection model & inference |
| OpenCV | 4.13.0 | Webcam capture, image processing, display |
| PyTorch | 2.12.0 | Deep learning backend for YOLOv8 |
| Gradio | 6.14.0 | Web-based frontend interface |
| NumPy | 2.4.5 | Numerical array operations |
| COCO Dataset | 2017 | Pre-training dataset (80 classes, 330K images) |

---

## 🗂️ Project Structure

```
yolov8-object-detection/
├── detector.py          # Core ObjectDetector class — model loading & inference
├── main.py              # OpenCV real-time webcam application
├── app.py               # Gradio web frontend
├── image_detect.py      # Static image detection (YOLOv8x)
├── outputs/             # Saved screenshots and annotated images
├── requirements.txt     # Python dependencies
└── README.md
```

### Module Descriptions

| File | Responsibility |
|------|---------------|
| `detector.py` | Wraps YOLOv8 model; handles loading, inference, bounding box drawing, and returning structured results |
| `main.py` | Opens webcam via DirectShow, runs detection loop, displays annotated frames with FPS counter |
| `app.py` | Gradio browser interface with live stream, detections table, stats panel, threshold slider |
| `image_detect.py` | Single-image detection using YOLOv8x for maximum accuracy |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- Windows / macOS / Linux
- A webcam (for live detection)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/yolov8-object-detection.git
   cd yolov8-object-detection
   ```

2. **Create and activate a virtual environment:**

   On Windows (Command Prompt — recommended over PowerShell):
   ```cmd
   python -m venv venv
   venv\Scripts\activate.bat
   ```

   On macOS / Linux:
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

   > ⚠️ **Windows users:** Use `cmd.exe`, not PowerShell. PowerShell may block `Activate.ps1` due to execution policy restrictions.

3. **Install dependencies:**
   ```bash
   pip install ultralytics opencv-python gradio numpy torch torchvision
   ```

   Or if a `requirements.txt` is provided:
   ```bash
   pip install -r requirements.txt
   ```

4. **Model weights are downloaded automatically** on first run (`yolov8n.pt` ~6MB, `yolov8x.pt` ~130MB via Ultralytics).

---

## ▶️ Usage

### 1. OpenCV Real-Time Webcam (Recommended for speed)
```bash
python main.py
```
- Runs YOLOv8n at 416×416 resolution
- Achieves **15–20 FPS** on CPU
- Press **`Q`** to quit, **`S`** to save a screenshot to `outputs/`

### 2. Gradio Web Interface
```bash
python app.py
```
- Opens at **`http://127.0.0.1:7860`** in your browser
- Features live webcam stream, detected objects table, confidence slider
- Runs YOLOv8s at 320×240 (5–8 FPS; web overhead is expected)

### 3. Static Image Detection
```bash
python image_detect.py
```
- Uses **YOLOv8x** (highest accuracy variant)
- Processes one image at ~4 seconds per frame
- Saves annotated result to `outputs/`

---

## 📊 Performance Results

Tested on **AMD Ryzen 5 PRO 5650U** (6 cores, 16 GB RAM, Windows 11) — CPU only, no GPU.

### FPS by Interface

| Model | Interface | Resolution | Avg FPS | Requirement |
|-------|-----------|-----------|---------|-------------|
| YOLOv8n | OpenCV (`main.py`) | 416×416 | **15–20 FPS** | >15 FPS ✅ |
| YOLOv8s | Gradio (`app.py`) | 320×240 | 5–8 FPS | Web overhead — expected |
| YOLOv8x | Image detect | Full res | ~0.25 FPS | N/A (accuracy mode) |

### Detection Accuracy (Sample Objects)

| Object | Typical Confidence |
|--------|--------------------|
| Person | 85–95% |
| Laptop | 90–97% |
| Keyboard | 80–92% |
| Cell Phone | 75–90% |
| Chair | 75–90% |
| Cup / Bottle | 70–88% |

### Confidence Threshold Guide

| Threshold | Effect | Use Case |
|-----------|--------|----------|
| 0.25 | Many detections, some false positives | Dense indoor scenes |
| 0.35–0.45 | Balanced — good accuracy, minimal false positives | **Default / general use** |
| 0.60+ | High-confidence only, may miss objects | Precision-critical applications |

---

## 🧠 Why YOLOv8?

Unlike two-stage detectors (R-CNN family) which first propose regions then classify them, YOLO performs detection as a **single regression problem in one forward pass** — making real-time CPU inference possible.

| Method | Approach | Speed | CPU Feasible |
|--------|---------|-------|-------------|
| R-CNN | Two-stage: propose → classify | Very slow | ❌ |
| Fast R-CNN | Shared conv features | Faster | ❌ |
| Faster R-CNN | Region Proposal Network | Moderate | ❌ |
| **YOLOv8 (ours)** | Single-stage unified detection | **Real-time** | ✅ |

### Dual-Model Strategy

| Task | Model | Reason |
|------|-------|--------|
| Live webcam | YOLOv8n (nano) | Fastest — 15+ FPS on CPU |
| Static images | YOLOv8x (extra-large) | Most accurate — speed not a constraint |

---

## ⚙️ Key Technical Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| Camera backend | `cv2.CAP_DSHOW` | FFMPEG backend failed on Windows |
| Inference resolution | 416×416 | ~2× faster than 640×640, meets FPS target |
| Web framework | Gradio | Built-in webcam streaming, minimal ML boilerplate |
| Gradio resolution | 320×240 | Reduces browser streaming overhead |
| Training approach | Pre-trained COCO weights | 80 classes ready instantly; no GPU training needed |

---

## 🚧 Challenges & Solutions

| Challenge | Solution |
|-----------|----------|
| PowerShell blocked `Activate.ps1` | Switched to `cmd.exe` and used `Activate.bat` |
| FFMPEG webcam backend failed on Windows | Used `cv2.CAP_DSHOW` explicitly |
| YOLOv8s at 640×640 only 8 FPS | Switched to YOLOv8n + reduced resolution to 416×416 |
| Gradio showing only 3–4 FPS | Resized to 320×240, tuned `stream_every` parameter |
| Nano model occasional misclassifications | Raised confidence threshold; used YOLOv8x for static images |

---

## 🔭 Future Improvements

- **GPU backend** integration (CUDA) for significantly higher FPS
- **Object tracking** across frames using DeepSORT or ByteTrack
- **Custom fine-tuning** on domain-specific datasets (medical, industrial, etc.)
- **FastAPI + WebRTC** deployment for low-latency browser streaming
- **Zone-based alerts** for surveillance use cases

---

## 📚 References

- [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com/)
- [COCO Dataset](https://cocodataset.org/)
- [OpenCV Documentation](https://docs.opencv.org/)
- [Gradio Documentation](https://www.gradio.app/docs/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- Redmon, J. et al. — *You Only Look Once: Unified, Real-Time Object Detection* (2016)

---

## 📄 License

This project was developed for academic purposes as part of the Computer Vision course at COMSATS University Islamabad. Not licensed for commercial use.
