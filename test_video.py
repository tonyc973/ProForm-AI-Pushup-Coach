import os
import cv2
import math
import urllib.request
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tensorflow.keras.models import load_model

# --- 1. Configuration ---
VIDEO_PATH = r"C:\Users\georg\Desktop\PushupTracker\Video Project.mp4"
MODEL_PATH = r"C:\Users\georg\Desktop\PushupTracker\pushup_skeleton_model_improved.h5"
FRAME_LIMIT = 30 
NUM_LANDMARKS = 33 * 4 

# --- 2. Initialize MediaPipe ---
if not os.path.exists('pose_landmarker.task'):
    print("Downloading MediaPipe Pose Model asset...")
    urllib.request.urlretrieve(
        'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task', 
        'pose_landmarker.task'
    )

base_options = python.BaseOptions(model_asset_path='pose_landmarker.task')
options = vision.PoseLandmarkerOptions(base_options=base_options, output_segmentation_masks=False)
detector = vision.PoseLandmarker.create_from_options(options)

def extract_and_normalize_features(video_path, frame_limit=FRAME_LIMIT):
    print(f"Analyzing form and normalizing geometry for: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): raise ValueError("Could not open video!")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total_frames - 1, frame_limit, dtype=int) if total_frames > frame_limit else np.arange(total_frames)

    frames_features = []
    current_frame = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
            
        if current_frame in indices:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = detector.detect(mp_image)
            
            if detection_result.pose_landmarks:
                landmarks = detection_result.pose_landmarks[0]
                
                # --- THE MAGIC MATH: TRANSLATION & SCALE INVARIANCE ---
                hip_x = (landmarks[23].x + landmarks[24].x) / 2.0
                hip_y = (landmarks[23].y + landmarks[24].y) / 2.0
                hip_z = (landmarks[23].z + landmarks[24].z) / 2.0
                
                shoulder_x = (landmarks[11].x + landmarks[12].x) / 2.0
                shoulder_y = (landmarks[11].y + landmarks[12].y) / 2.0
                shoulder_z = (landmarks[11].z + landmarks[12].z) / 2.0
                
                torso_size = math.sqrt((shoulder_x - hip_x)**2 + (shoulder_y - hip_y)**2 + (shoulder_z - hip_z)**2)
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
                
        current_frame += 1
        if len(frames_features) == frame_limit: break
            
    cap.release()
    while len(frames_features) < frame_limit: frames_features.append(np.zeros(NUM_LANDMARKS).tolist())
    return np.array(frames_features)

def main():
    model = load_model(MODEL_PATH)
    sequence = extract_and_normalize_features(VIDEO_PATH)
    sequence_expanded = np.expand_dims(sequence, axis=0) 
    
    prediction = model.predict(sequence_expanded, verbose=0)[0] 
    confidence_correct, confidence_incorrect = prediction[0], prediction[1]
    
    if confidence_correct > confidence_incorrect:
        print(f"\n✅ CORRECT PUSHUP ({confidence_correct * 100:.1f}%)")
    else:
        print(f"\n❌ INCORRECT PUSHUP ({confidence_incorrect * 100:.1f}%)")

if __name__ == "__main__":
    main()