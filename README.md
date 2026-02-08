# Machine Learning Projects

This repository contains a collection of machine learning, computer vision, and AI projects ranging from real-time interactive applications to data analysis notebooks.

## Projects

### 1. AI Facial Emotion Recognition
*   **File:** `ai_facial_exp.py`
*   **Description:** A real-time facial emotion recognition system.
*   **Tech Stack:** OpenCV, MediaPipe, TensorFlow/Keras.
*   **Features:**
    *   Uses a pre-trained deep learning model (`emotion_model.h5`) to classify emotions.
    *   Detects faces using MediaPipe.
    *   Recognizes emotions: **Angry, Happy, Neutral, Sad, Surprise**.
    *   Implements prediction smoothing for stable output.

### 2. Air Guitar
*   **File:** `air_guiter.py`
*   **Description:** A virtual air guitar allowing you to play chords with hand gestures.
*   **Tech Stack:** OpenCV, MediaPipe, Pygame.
*   **Features:**
    *   **Left Hand:** Selects chords (Am, Bm, Cm, Dm, Em, Fm, Gm) based on horizontal position.
    *   **Right Hand:** Strums to play sounds.
    *   **Volume Control:** Controlled by the distance between your hands.

### 3. Facial Expression Detection (Geometric)
*   **File:** `facial_exp.py`
*   **Description:** A lightweight, rule-based facial expression detector.
*   **Tech Stack:** OpenCV, MediaPipe FaceMesh.
*   **Features:**
    *   Uses facial landmark geometry (mouth width/height ratios) instead of a neural network.
    *   Detects: **Surprised 😮, Happy 😊, Angry 😠, Neutral 😐**.

### 4. Hand Movement Detector
*   **File:** `hand_mov_detector.py`
*   **Description:** A simple script to detect the direction of hand swipes.
*   **Tech Stack:** OpenCV, MediaPipe.
*   **Features:**
    *   Tracks hand velocity.
    *   Detects movements: **Up, Down, Left, Right**.

### 5. Breast Cancer Detection
*   **Directory:** `Breast Cancer/`
*   **File:** `Breast_cancer_detection.ipynb`
*   **Description:** A Jupyter Notebook project for analyzing data and detecting breast cancer using machine learning algorithms.

### 6. Fake News Detection
*   **Directory:** `Fake News/`
*   **File:** `Fake news detection.ipynb`
*   **Description:** A Jupyter Notebook project focused on classifying news articles as real or fake using Natural Language Processing (NLP) techniques.

## Dependencies

To run these projects, you will need the following Python libraries:

```bash
pip install opencv-python mediapipe numpy pygame tensorflow pandas scikit-learn matplotlib notebook
```

## Usage

### Running Python Scripts
For the real-time computer vision projects, simply run the script with Python:

```bash
# Emotion Recognition
python ai_facial_exp.py

# Air Guitar
python air_guiter.py

# Geometric Expression Detection
python facial_exp.py

# Hand Movement Detector
python hand_mov_detector.py
```

*Note: Ensure you have a webcam connected.*

### Running Notebooks
Navigate to the project directory and start Jupyter Notebook:

```bash
cd "Breast Cancer"
# or
cd "Fake News"

jupyter notebook
```
