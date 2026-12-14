import streamlit as st
import cv2
import numpy as np
from PIL import Image
from vision.detector import load_detector, detect_image, track_video
from vision.lanes import detect_lanes
from vision.ocr import read_text
from vision.scene import describe_detections, estimate_distance

st.set_page_config(page_title="Blind Vision AI", page_icon="👁️", layout="wide")
st.title("👁️ Blind Vision AI")
st.caption("Computer vision assistant for object detection, vehicle tracking, lane visualization and text reading.")

st.warning(
    "Research and portfolio demonstration only. It is NOT a mobility aid or autonomous-driving system. "
    "Do not rely on its detections, distance estimates, lane markings or audio descriptions to cross roads, "
    "navigate traffic or make safety decisions."
)

with st.sidebar:
    st.header("Vision settings")
    model_name = st.selectbox("YOLO model", ["yolov8n.pt", "yolov8s.pt"], index=0)
    confidence = st.slider("Detection confidence", 0.10, 0.90, 0.35, 0.05)
    st.caption("The model weights are downloaded by Ultralytics on first use.")
    st.markdown("**Techniques included**")
    st.write("YOLO object detection · ByteTrack tracking · OpenCV lane visualization · EasyOCR · heuristic distance estimation")

tab1, tab2, tab3 = st.tabs(["Image analysis", "Video analysis", "How it works"])

@st.cache_resource
def get_model(name):
    return load_detector(name)

with tab1:
    upload = st.file_uploader("Upload a street / vehicle image", type=["jpg", "jpeg", "png"], key="image")
    if upload:
        pil = Image.open(upload).convert("RGB")
        frame = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        c1, c2 = st.columns(2)
        with c1:
            st.image(pil, caption="Original image", use_container_width=True)
        run = st.button("Analyze image", type="primary")
        if run:
            try:
                with st.spinner("Loading model and detecting objects..."):
                    model = get_model(model_name)
                    annotated, detections = detect_image(model, frame, confidence)
                    lane_img, lane_found = detect_lanes(annotated)
                with c2:
                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="YOLO detections", use_container_width=True)
                st.subheader("Detected objects")
                if detections:
                    st.dataframe(detections, use_container_width=True, hide_index=True)
                    st.markdown("**Scene description**")
                    st.write(describe_detections(detections))
                    st.caption("Distance values are rough image-based estimates only; camera calibration and object size assumptions may be wrong.")
                    st.dataframe(estimate_distance(detections), use_container_width=True, hide_index=True)
                else:
                    st.info("No objects passed the selected confidence threshold.")
                st.subheader("OpenCV lane visualization")
                st.image(cv2.cvtColor(lane_img, cv2.COLOR_BGR2RGB), use_container_width=True)
                st.caption("Lane overlay is a classical image-processing visualization, not a road-boundary guarantee.")
                st.write("Lane-like line segments detected." if lane_found else "No clear lane-like segments detected.")
                st.subheader("OCR – read visible text")
                if st.button("Read text in image"):
                    with st.spinner("Running EasyOCR (first run may download language data)..."):
                        text_lines = read_text(frame)
                    st.write("\n".join(text_lines) if text_lines else "No readable text found.")
            except Exception as e:
                st.error(f"Analysis failed: {e}")
                st.info(
                    "If the model fails to load on its first run, install the dependencies from "
                    "requirements.txt and check internet access for the weights download."
                )

with tab2:
    video = st.file_uploader("Upload a short road / driving video", type=["mp4", "mov", "avi"], key="video")
    max_frames = st.slider("Maximum frames to analyze", 10, 120, 40, 10)
    if video and st.button("Track objects in video", type="primary"):
        try:
            model = get_model(model_name)
            with st.spinner("Analyzing sampled video frames. This may take a while..."):
                output_path, summary, processed_frames = track_video(
                    model, video.getvalue(), confidence, max_frames
                )
            st.success(f"Processed {processed_frames} sampled frames.")
            st.video(output_path)
            st.subheader("Tracking summary")
            if summary:
                st.dataframe(summary, use_container_width=True, hide_index=True)
            else:
                st.info("No tracked objects found.")
        except Exception as e:
            st.error(f"Video analysis failed: {e}")

with tab3:
    st.subheader("System architecture")
    st.code("""
Streamlit UI
   |
   +-- Image / Video upload
          |
          +-- YOLO object detection
          |      +-- cars, people, buses, bikes, traffic lights...
          |
          +-- ByteTrack multi-object tracking (video)
          |
          +-- OpenCV lane-line visualization
          |
          +-- EasyOCR text extraction
          |
          +-- Scene summary + approximate image-size heuristic
   |
   +-- Results tables, annotated media and reports
""", language="text")
    st.markdown("""
    **Important engineering note:** This starter runs inference locally. It does not include a trained custom Tesla/autonomous-driving model, calibrated depth sensor, GPS navigation, collision prediction or production-grade assistive-device certification.
    """)
