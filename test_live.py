import os
import cv2
import math  # <-- Don't forget this!
import urllib.request
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tensorflow.keras.models import load_model

# --- 1. Configuration ---
MODEL_PATH = r"C:\Users\georg\Desktop\PushupTracker\pushup_skeleton_model_improved.h5"
FRAME_LIMIT = 30 
NUM_LANDMARKS = 33 * 4 

# Buffer settings for Real-Time
BUFFER_STRIDE = 3  # Only save every 3rd frame to stretch our memory to ~3 seconds of motion

# --- 2. Initialize Modern MediaPipe Tasks API ---
if not os.path.exists('pose_landmarker.task'):
    print("Downloading MediaPipe Pose Model asset...")
    urllib.request.urlretrieve(
        'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task', 
        'pose_landmarker.task'
    )

base_options = python.BaseOptions(model_asset_path='pose_landmarker.task')
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=False)
detector = vision.PoseLandmarker.create_from_options(options)

def main():
    print("Loading AI Model...")
    model = load_model(MODEL_PATH)
    
    # Initialize the Webcam
    print("Starting Webcam... Press 'q' to quit.")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam! Make sure no other app is using it.")

    # Variables for our Sliding Window
    pose_buffer = []
    frame_counter = 0
    
    # Default UI state
    result_text = "INITIALIZING..."
    theme_color = (255, 255, 0) # Cyan/Yellow waiting color
    
    skeleton_connections = [
        (11,12), (11,13), (13,15), (12,14), (14,16), # Arms & Shoulders
        (11,23), (12,24), (23,24),                   # Torso
        (23,25), (24,26), (25,27), (26,28)           # Legs
    ]

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: 
            print("Webcam disconnected.")
            break 
        
        # Mirror the frame so it acts like a natural mirror
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        frame_counter += 1

        # Process MediaPipe Vision
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect(mp_image)

        current_landmarks = []
        is_in_position = False # Our Smart Gate trigger
        
        if detection_result.pose_landmarks:
            landmarks = detection_result.pose_landmarks[0]
            
            # Draw the skeleton live
            for p1, p2 in skeleton_connections:
                if p1 < len(landmarks) and p2 < len(landmarks):
                    x1, y1 = int(landmarks[p1].x * w), int(landmarks[p1].y * h)
                    x2, y2 = int(landmarks[p2].x * w), int(landmarks[p2].y * h)
                    
                    if landmarks[p1].visibility > 0.5 and landmarks[p2].visibility > 0.5:
                        cv2.line(frame, (x1, y1), (x2, y2), theme_color, 3)

            # --- THE MISSING MATH FIX ---
            hip_x = (landmarks[23].x + landmarks[24].x) / 2.0
            hip_y = (landmarks[23].y + landmarks[24].y) / 2.0
            hip_z = (landmarks[23].z + landmarks[24].z) / 2.0
            
            shoulder_x = (landmarks[11].x + landmarks[12].x) / 2.0
            shoulder_y = (landmarks[11].y + landmarks[12].y) / 2.0
            shoulder_z = (landmarks[11].z + landmarks[12].z) / 2.0
            
            torso_size = math.sqrt((shoulder_x - hip_x)**2 + (shoulder_y - hip_y)**2 + (shoulder_z - hip_z)**2)
            if torso_size < 0.001: torso_size = 0.001

            for lm in landmarks:
                # Divide by torso_size so the AI understands the scale!
                norm_x = (lm.x - hip_x) / torso_size
                norm_y = (lm.y - hip_y) / torso_size
                norm_z = (lm.z - hip_z) / torso_size
                current_landmarks.extend([norm_x, norm_y, norm_z, lm.visibility])
                
                if lm.visibility > 0.5:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 6, (255, 255, 255), cv2.FILLED) 
                    cv2.circle(frame, (cx, cy), 8, theme_color, 2)              
            
            # --- THE SMART GATE CHECK ---
            hips_visible = landmarks[23].visibility > 0.5 or landmarks[24].visibility > 0.5
            ankles_visible = landmarks[27].visibility > 0.5 or landmarks[28].visibility > 0.5
            
            if hips_visible and ankles_visible:
                is_in_position = True
                
        else:
            # No person detected at all
            current_landmarks = np.zeros(NUM_LANDMARKS).tolist()

        # --- SLIDING WINDOW & PREDICTION LOGIC ---
        if not is_in_position:
            pose_buffer.clear()
            result_text = "PLEASE SHOW FULL BODY..."
            theme_color = (0, 255, 255) 
            
        else:
            if frame_counter % BUFFER_STRIDE == 0:
                pose_buffer.append(current_landmarks)
                
                if len(pose_buffer) > FRAME_LIMIT:
                    pose_buffer.pop(0)

            # Once we have exactly 30 frames of full-body motion, make a guess!
            if len(pose_buffer) == FRAME_LIMIT:
                sequence_expanded = np.expand_dims(np.array(pose_buffer), axis=0)
                prediction = model.predict(sequence_expanded, verbose=0)[0]
                
                confidence_correct = prediction[0]
                confidence_incorrect = prediction[1]
                
                if max(confidence_correct, confidence_incorrect) > 0.60:
                    if confidence_correct > confidence_incorrect:
                        result_text = f"CORRECT PUSHUP ({confidence_correct * 100:.0f}%)"
                        theme_color = (0, 255, 0) # Green
                    else:
                        result_text = f"INCORRECT PUSHUP ({confidence_incorrect * 100:.0f}%)"
                        theme_color = (0, 0, 255) # Red
                else:
                    result_text = "ANALYZING FORM..."
                    theme_color = (255, 255, 0) # Cyan

        # --- DRAW UI ---
        box_width = min(600, int(w * 0.9))
        cv2.rectangle(frame, (10, 10), (box_width, 70), (0, 0, 0), cv2.FILLED)
        cv2.rectangle(frame, (10, 10), (box_width, 70), theme_color, 2)
        cv2.putText(frame, result_text, (25, 50), cv2.FONT_HERSHEY_SIMPLEX, min(1.0, w/800), theme_color, max(1, int(w/400)), cv2.LINE_AA)

        # Show the live feed!
        cv2.imshow("LIVE Pushup Tracker", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Clean up hardware
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()