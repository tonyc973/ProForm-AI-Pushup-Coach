# 🚀 ProForm AI: Your Kinematic Pushup Coach

![Python](demo.png)



**ProForm AI** is an end-to-end, biomechanically aware Computer Vision application that analyzes pushup form and gives recommendations based on that. It goes beyond simple rep counting by utilizing a custom-trained LSTM neural network to evaluate geometric kinematics, and integrates with OpenAI API to act as a virtual personal trainer.

---

## ✨ Key Features

* **Biomechanical Normalization:** Strips away environmental noise. The pipeline utilizes Translation Invariance (hip-centering) and Scale Invariance (torso-sizing) to track pure 3D joint angles, ignoring camera position and user height.
* **Temporal Sequence Learning:** Uses a custom LSTM (Long Short-Term Memory) neural network trained on a Kaggle dataset (on Kaggle GPU P100) to learn motion over time, not just static frames (https://www.kaggle.com/datasets/mohamadashrafsalama/pushup)
* **LLM Form Coaching:** Translates geometric failures (e.g., *back angle = 145°*) into natural language prompts. OpenAI's `gpt-4o` generates highly specific, professional coaching advice based on the exact degree of your mistake.
* **Professional Dashboard:** Built on Streamlit, the UI features side-by-side video rendering with a live skeleton overlay and a real-time biometric telemetry dashboard.

---

## 🧠 Under the Hood (How it Works)

1. **Vision Extraction:** MediaPipe extracts 33 3D landmarks (132 coordinates) per frame.
2. **Geometric Normalization:** The algorithm mathematically drags the user's hips to `(0,0,0)` and scales their torso size to `1.0`. 
3. **Sliding Window Inference:** A 30-frame temporal window is passed into the Keras `.h5` model to classify the movement as `Correct` or `Incorrect`.
4. **Trigonometric Analysis:** High school math calculates the exact angles of the user's elbows and back posture.
5. **AI Translation:** The binary classification and joint angles are passed to OpenAI to generate actionable feedback.

---

## 🛠️ Installation & Quick Start

### Prerequisites
You will need Python 3.10+ and an OpenAI API Key.

### Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/tonyc973/ProForm-AI-Pushup-Coach.git
   cd ProForm-AI-Pushup-Coach
### Run the app
2. Create and activate venv
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ### run the application with streamlit command
   streamlit run app.py
   ### or you can test it with a video input path in the test_video.py script 
