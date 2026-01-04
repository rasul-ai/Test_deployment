"""
YOLOv8 Real-Time Webcam Inference App with Streamlit
This Streamlit app loads your custom YOLOv8 model ('yolo_weights/best.pt') and runs real-time object detection on the user's webcam feed.
Optimized for lightweight deployment on Render's free tier. Uses Ultralytics' StreamlitInference for seamless live inference.

Key Features:
- Sidebar for source selection (webcam/video/image), confidence/IoU thresholds, object tracking, and class filtering.
- Real-time webcam access (select 'webcam' in sidebar and click 'Start Inference').
- Side-by-side display of original and annotated frames.
- Auto-handles model loading and UI.

Requirements (update your requirements.txt):
streamlit>=1.29.0
ultralytics>=8.3.0

Deployment on Render (Free Tier):
1. Update your GitHub repo with this app.py, requirements.txt, and yolo_weights/best.pt.
2. On Render: Build Command: pip install -r requirements.txt
3. Start Command: streamlit run app.py --server.port $PORT --server.address 0.0.0.0
4. Free tier notes: Webcam client-side; inference on 0.1 CPU may lag (~5-15 FPS for nano model). Use YOLOv8n for best perf.
5. Access app; select 'webcam' in sidebar, adjust settings, click 'Start Inference'. Grant camera permission.

Notes:
- Model loads once on startup (~10-30s).
- Supports YOLOv8/YOLO11; labels auto from model.
- For custom tweaks: Extend the Inference class if needed.
"""

import streamlit as st
from ultralytics.solutions.streamlit_inference import Inference

# Page config (optional; Inference handles most UI)
# st.set_page_config(page_title="YOLOv8 Real-Time Inference", page_icon="🎥", layout="wide")

# Create and run the inference app
# Adjust model path as needed
inf = Inference(model="yolo_weights/best.pt")

# This launches the full UI with sidebar controls and inference
inf.inference()