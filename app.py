import os
import cv2
import math
import tempfile
import numpy as np
import streamlit as st
from openai import OpenAI
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tensorflow.keras.models import load_model

# --- 1. PROFESSIONAL UI CONFIGURATION ---
st.set_page_config(page_title="ProForm AI | Pushup Analysis", page_icon="📈", layout="wide")

# Custom CSS to make it look sleeker
st.markdown("""
    <style>
    .main-header { font-size: 2.5rem; font-weight: 700; color: #1E3A8A; margin-bottom: 0;}
    .sub-header { font-size: 1.2rem; color: #6B7280; margin-bottom: 2rem;}
    .metric-card { background-color: #F3F4F6; padding: 1rem; border-radius: 0.5rem; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">ProForm AI: Kinematic Pushup Analysis</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload your session for real-time biomechanical tracking and AI-generated coaching.</p>', unsafe_allow_html=True)

# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("1. Upload a side-profile pushup video.\n2. The Neural Network analyzes your geometry.\n3. GPT-4o provides targeted form corrections.")

# --- 2. AI SYSTEM INITIALIZATION ---
MODEL_PATH = "pushup_skeleton_model_improved.h5"
FRAME_LIMIT = 30 
NUM_LANDMARKS = 33 * 4 

@st.cache_resource
def load_ai_models():
    if not os.path.exists(MODEL_PATH):
        st.error(f"⚠️ Critical Error: `{MODEL_PATH}` not found in the directory.")
        return None, None
    
    lstm = load_model(MODEL_PATH)

    if not os.path.exists('pose_landmarker.task'):
        with st.spinner("Downloading MediaPipe Pose Asset..."):
            urllib.request.urlretrieve(
                'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task', 
                'pose_landmarker.task'
            )
            
    base_options = python.BaseOptions(model_asset_path='pose_landmarker.task')
    options = vision.PoseLandmarkerOptions(base_options=base_options, output_segmentation_masks=False)
    pose_detector = vision.PoseLandmarker.create_from_options(options)
    
    return lstm, pose_detector

# --- 3. MATH HELPER ---
def calculate_angle(a, b, c):
    """Calculates the 2D angle between 3 points."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0: angle = 360 - angle
    return angle

# --- 4. MAIN APPLICATION PIPELINE ---
lstm_model, detector = load_ai_models()

uploaded_file = st.file_uploader("Drop your video file here (MP4/MOV)", type=["mp4", "mov"])

if uploaded_file is not None and lstm_model is not None:
    # Set up the UI columns
    col1, col2 = st.columns([1.5, 1])
    
    with col1:
        st.markdown("### 🎥 Vision Tracking")
        video_placeholder = st.empty()
        progress_bar = st.progress(0)

    # Save video to temp file
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tfile.write(uploaded_file.read())
    
    cap = cv2.VideoCapture(tfile.name)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total_frames - 1, FRAME_LIMIT, dtype=int) if total_frames > FRAME_LIMIT else np.arange(total_frames)

    frames_features = []
    current_frame = 0
    min_back_angle, min_elbow_angle = 180.0, 180.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
            
        if current_frame in indices:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = detector.detect(mp_image)
            
            if detection_result.pose_landmarks:
                landmarks = detection_result.pose_landmarks[0]
                
                # Biometrics
                shoulder = [landmarks[11].x, landmarks[11].y]
                hip = [landmarks[23].x, landmarks[23].y]
                ankle = [landmarks[27].x, landmarks[27].y]
                back_angle = calculate_angle(shoulder, hip, ankle)
                if back_angle < min_back_angle: min_back_angle = back_angle

                elbow = [landmarks[13].x, landmarks[13].y]
                wrist = [landmarks[15].x, landmarks[15].y]
                elbow_angle = calculate_angle(shoulder, elbow, wrist)
                if elbow_angle < min_elbow_angle: min_elbow_angle = elbow_angle

                # Render skeleton overlay
                h, w, _ = frame.shape
                for lm in landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(rgb_frame, (cx, cy), 6, (0, 255, 128), -1)

                video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

                # Neural Network Normalization Math
                hip_x = (landmarks[23].x + landmarks[24].x) / 2.0
                hip_y = (landmarks[23].y + landmarks[24].y) / 2.0
                hip_z = (landmarks[23].z + landmarks[24].z) / 2.0
                
                sh_x = (landmarks[11].x + landmarks[12].x) / 2.0
                sh_y = (landmarks[11].y + landmarks[12].y) / 2.0
                sh_z = (landmarks[11].z + landmarks[12].z) / 2.0
                
                torso_size = math.sqrt((sh_x - hip_x)**2 + (sh_y - hip_y)**2 + (sh_z - hip_z)**2)
                if torso_size < 0.001: torso_size = 0.001

                frame_data = []
                for lm in landmarks:
                    norm_x = (lm.x - hip_x) / torso_size
                    norm_y = (lm.y - hip_y) / torso_size
                    norm_z = (lm.z - hip_z) / torso_size
                    frame_data.extend([norm_x, norm_y, norm_z, lm.visibility])
                
                frames_features.append(frame_data)
            else:
                frames_features.append(np.zeros(NUM_LANDMARKS).tolist())
                
            progress_bar.progress(len(frames_features) / FRAME_LIMIT)
                
        current_frame += 1
        if len(frames_features) == FRAME_LIMIT: break
            
    cap.release()
    progress_bar.empty()
    while len(frames_features) < FRAME_LIMIT: frames_features.append(np.zeros(NUM_LANDMARKS).tolist())
    
    # --- 5. PREDICTION & DASHBOARD DISPLAY ---
    sequence_expanded = np.expand_dims(np.array(frames_features), axis=0) 
    prediction = lstm_model.predict(sequence_expanded, verbose=0)[0] 
    
    is_correct = prediction[0] > prediction[1]
    confidence = max(prediction[0], prediction[1]) * 100
    status_text = "PASSED" if is_correct else "FAILED"

    with col2:
        st.markdown("### 📊 Session Analytics")
        
        # Professional Metric Layout
        m1, m2 = st.columns(2)
        m1.metric(label="Form Classification", value=status_text, delta=f"{confidence:.1f}% Confidence", delta_color="normal" if is_correct else "inverse")
        m2.metric(label="Back Straightness", value=f"{min_back_angle:.0f}°", delta="Target: 170°-180°", delta_color="off")
        
        m3, m4 = st.columns(2)
        m3.metric(label="Max Elbow Dip", value=f"{min_elbow_angle:.0f}°", delta="Target: ≤ 90°", delta_color="off")
        m4.metric(label="Data Points Processed", value=f"{FRAME_LIMIT * NUM_LANDMARKS:,}")
        
        st.divider()
        st.markdown("### 🤖 Coach's Assessment")
        
        if api_key:
            with st.spinner("Generating biomechanical assessment..."):
                try:
                    client = OpenAI(api_key=api_key)
                    prompt = f"""
                    You are an elite, professional fitness coach. You are looking at a biomechanical report for a user's pushup.
                    - AI Classification: {status_text}
                    - The user's lowest back angle was {min_back_angle:.0f}° (perfect is 180° straight).
                    - The user's lowest elbow dip was {min_elbow_angle:.0f}° (perfect is 90° or lower).
                    
                    Write a highly professional, 2-to-3 sentence assessment. If they failed, precisely tell them how to fix their geometry. If they passed, give them a professional compliment on their form based on the angles. Do not use emojis.
                    """
                    
                    response = client.chat.completions.create(
                        model="gpt-4o",
                        messages=[{"role": "user", "content": prompt}]
                    )
                    
                    # Display the text cleanly
                    if is_correct:
                        st.success(response.choices[0].message.content)
                    else:
                        st.error(response.choices[0].message.content)
                        
                except Exception as e:
                    st.error(f"Failed to connect to OpenAI: {e}")
        else:
            st.info("Input your OpenAI API key in the sidebar to unlock professional text-based form correction.")