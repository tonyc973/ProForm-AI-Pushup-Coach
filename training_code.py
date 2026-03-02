### Last version
import os
import cv2
import math
import numpy as np
import mediapipe as mp
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# --- 1. Initialize MediaPipe ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5)

# Hyperparameters
FRAME_LIMIT = 30
NUM_LANDMARKS = 33 * 4 

# --- 2. The Ultimate Feature Extractor (Translation & Scale Invariance) ---
def extract_and_normalize_features(video_path, frame_limit=FRAME_LIMIT):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Uniformly sample exactly 30 frames across the whole video
    if total_frames > frame_limit:
        indices = np.linspace(0, total_frames - 1, frame_limit, dtype=int)
    else:
        indices = np.arange(total_frames)

    frames_features = []
    current_frame = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
            
        if current_frame in indices:
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image)
            
            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                
                # A. Find the Hip Center (To fix Position/Translation)
                hip_x = (landmarks[23].x + landmarks[24].x) / 2.0
                hip_y = (landmarks[23].y + landmarks[24].y) / 2.0
                hip_z = (landmarks[23].z + landmarks[24].z) / 2.0

                # B. Find the Shoulder Center
                shoulder_x = (landmarks[11].x + landmarks[12].x) / 2.0
                shoulder_y = (landmarks[11].y + landmarks[12].y) / 2.0
                shoulder_z = (landmarks[11].z + landmarks[12].z) / 2.0

                # C. Calculate Torso Size (To fix Scale/Distance to camera)
                # 3D Distance Formula: sqrt( (x2-x1)^2 + (y2-y1)^2 + (z2-z1)^2 )
                torso_size = math.sqrt(
                    (shoulder_x - hip_x)**2 + 
                    (shoulder_y - hip_y)**2 + 
                    (shoulder_z - hip_z)**2
                )
                
                # Safety check to prevent dividing by zero if the skeleton glitches
                if torso_size < 0.001: 
                    torso_size = 0.001

                frame_data = []
                for lm in landmarks:
                    # D. THE MAGIC MATH: Subtract Hips, Divide by Torso Size
                    norm_x = (lm.x - hip_x) / torso_size
                    norm_y = (lm.y - hip_y) / torso_size
                    norm_z = (lm.z - hip_z) / torso_size
                    
                    frame_data.extend([norm_x, norm_y, norm_z, lm.visibility])
                
                frames_features.append(frame_data)
            else:
                # If no body is found, pad with zeros
                frames_features.append(np.zeros(NUM_LANDMARKS).tolist())
                
        current_frame += 1
        if len(frames_features) == frame_limit: break
            
    cap.release()
    
    # Pad if the video was too short
    while len(frames_features) < frame_limit: 
        frames_features.append(np.zeros(NUM_LANDMARKS).tolist())
        
    return np.array(frames_features)

# --- 3. Load and Process Data ---
print("Extracting mathematically normalized skeleton features...")
print("This will take a few minutes, but it builds a vastly superior dataset...")

base_path = '/kaggle/input/datasets/mohamadashrafsalama/pushup'
correct_dir = os.path.join(base_path, 'Correct sequence')
incorrect_dir = os.path.join(base_path, 'Wrong sequence')

X_data, y_labels = [], []

for video_name in os.listdir(correct_dir):
    if video_name.endswith(('.mp4', '.avi', '.mov')):
        X_data.append(extract_and_normalize_features(os.path.join(correct_dir, video_name)))
        y_labels.append(0) # 0 = Correct

for video_name in os.listdir(incorrect_dir):
    if video_name.endswith(('.mp4', '.avi', '.mov')):
        X_data.append(extract_and_normalize_features(os.path.join(incorrect_dir, video_name)))
        y_labels.append(1) # 1 = Incorrect

# Convert to final matrices
X_data = np.array(X_data, dtype='float32') 
y_labels = to_categorical(np.array(y_labels)) 

# Create the Training (80%) and Vault/Testing (20%) datasets
X_train, X_test, y_train, y_test = train_test_split(X_data, y_labels, test_size=0.2, random_state=42)

# --- 4. Build the Brain (Neural Network) ---
model = Sequential([
    LSTM(64, return_sequences=False, input_shape=(FRAME_LIMIT, NUM_LANDMARKS)),
    Dropout(0.5), # Kills 50% of neurons randomly to force true learning
    Dense(32, activation='relu'),
    Dense(2, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# --- 5. Train with Early Stopping ---
# The AI will stop training the moment it starts memorizing instead of learning
early_stop = EarlyStopping(
    monitor='val_loss', 
    patience=15, # Wait 15 epochs to see if it improves before pulling the plug
    restore_best_weights=True # Automatically rewinds to the smartest version
)

print("Training the ultimate LSTM model...")
history = model.fit(
    X_train, y_train, 
    epochs=150, # Set high, but EarlyStopping will naturally cut it short
    batch_size=16, 
    validation_data=(X_test, y_test),
    callbacks=[early_stop]
)

# --- 6. Evaluate and Save ---
loss, accuracy = model.evaluate(X_test, y_test)
print(f'\n=======================================')
print(f'🏆 FINAL TEST ACCURACY: {accuracy * 100:.2f}%')
print(f'=======================================')

model.save('pushup_skeleton_model.h5')
print("Model saved successfully! Download it and plug it into your Windows scripts.")