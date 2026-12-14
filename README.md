# Blind Vision AI — Computer Vision Full-Stack Project

A Streamlit-based computer vision portfolio project inspired by autonomous-driving perception and assistive scene understanding.

## Features and techniques
1. **Object detection:** Ultralytics YOLOv8 pretrained COCO model; bounding boxes, class labels and confidence.
2. **Multi-object tracking:** ByteTrack through `model.track()` for video object IDs.
3. **Lane-line visualization:** OpenCV grayscale, Gaussian blur, Canny edge detection, polygon ROI and Hough Line Transform.
4. **OCR:** EasyOCR extracts visible text from an image.
5. **Scene description:** summarizes detected object classes.
6. **Approximate relative-size heuristic:** shows a clearly labelled rough image-based value; it is not metric depth estimation.
7. **Frontend:** Streamlit only.

## Folder structure
```text
blind_vision_project/
├── app.py
├── vision/
│   ├── __init__.py
│   ├── detector.py
│   ├── lanes.py
│   ├── ocr.py
│   └── scene.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Setup (Windows PowerShell)
Python 3.10 or 3.11 is recommended. Install a PyTorch build suitable for your CPU/GPU from the official PyTorch installation selector if the default install does not fit your machine.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The first YOLO run downloads model weights. The first OCR run may download EasyOCR language data. Internet access is needed for these first downloads.

## Model classes
The pretrained COCO model can detect common classes such as person, bicycle, car, motorcycle, bus, truck and traffic light, along with many everyday objects. It is not a Tesla-trained model and does not provide vehicle make/model identification.

## Important limitations
- This is a learning and portfolio prototype, not a certified assistive product, autonomous vehicle system or road-safety device.
- Never rely on it for crossing roads, navigation, collision avoidance or driving decisions.
- A single RGB image cannot provide reliable physical distance without calibration, known object dimensions or depth sensors. The displayed size heuristic is not real distance.
- Lane Hough lines are basic visual overlays and can fail with curves, shadows, worn markings, rain or night scenes.
- OCR quality depends on image resolution, lighting, angle and language.
- Video is sampled to limit processing time; tracking IDs may change or be missed.

## Suggested next upgrades
- Replace heuristic distance with stereo/depth estimation (MiDaS or Depth Anything) and clearly communicate uncertainty.
- Add custom-trained road-user model using a labelled dataset such as BDD100K or KITTI, respecting dataset terms.
- Add lane segmentation model (e.g. YOLO segmentation or a dedicated lane model).
- Add evaluation: precision, recall, mAP50-95, IDF1/HOTA for tracking, OCR character error rate.
- Add tests, structured logging, model configuration, Docker and CI.
- Add optional text-to-speech after validating latency and usability with users.

## GitHub upload
Create a new empty GitHub repository named `blind-vision-project`, then run these commands from this folder:

```bash
git init
git add .
git commit -m "Build Blind Vision computer vision application"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/blind-vision-project.git
git push -u origin main
```

Do not commit model weight files, videos, virtual environments or secrets.
