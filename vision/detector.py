import cv2
import tempfile
import os
from collections import Counter

def load_detector(model_name="yolov8n.pt"):
    from ultralytics import YOLO
    return YOLO(model_name)

def detect_image(model, frame, confidence=0.35):
    results = model.predict(source=frame, conf=confidence, verbose=False)
    result = results[0]
    annotated = result.plot()
    detections = []
    if result.boxes is not None:
        names = result.names
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            detections.append({
                "object": names.get(cls_id, str(cls_id)),
                "confidence": round(conf, 3),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "box_width_px": max(0, x2 - x1),
                "box_height_px": max(0, y2 - y1)
            })
    return annotated, detections

def track_video(model, video_bytes, confidence=0.35, max_frames=40):
    suffix = ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(video_bytes)
        input_path = f.name
    output_path = tempfile.mktemp(suffix=".mp4")
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        os.unlink(input_path)
        raise ValueError("Could not open this video file.")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, total // max_frames)
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (width, height))
    counts = Counter()
    frame_index = 0
    processed = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % stride == 0 and processed < max_frames:
                results = model.track(
                    source=frame, conf=confidence, persist=True,
                    tracker="bytetrack.yaml", verbose=False
                )
                result = results[0]
                annotated = result.plot()
                writer.write(annotated)
                processed += 1
                if result.boxes is not None:
                    for box in result.boxes:
                        cls_id = int(box.cls[0].item())
                        name = result.names.get(cls_id, str(cls_id))
                        track_id = int(box.id[0].item()) if box.id is not None else -1
                        counts[(name, track_id)] += 1
            frame_index += 1
    finally:
        cap.release()
        writer.release()
        os.unlink(input_path)

    summary = [
        {"object": name, "track_id": tid, "sampled_detections": count}
        for (name, tid), count in counts.most_common()
    ]
    return output_path, summary, processed
