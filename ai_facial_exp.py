import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from collections import deque

# ===============================
# Load Emotion Model
# ===============================
model = load_model("emotion_model.h5")

# Reduced & realistic emotion classes
emotion_labels = ['Angry', 'Happy', 'Neutral', 'Sad', 'Surprise']

# ===============================
# MediaPipe Face Detection
# ===============================
mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.6
)

# ===============================
# Emotion Smoothing Buffer
# ===============================
emotion_buffer = deque(maxlen=15)

# ===============================
# Webcam
# ===============================
cap = cv2.VideoCapture(0)

# ===============================
# Main Loop
# ===============================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb)

    if results.detections:
        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box

            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            bw = int(bbox.width * w)
            bh = int(bbox.height * h)

            # -------------------------------
            # Padding for better face context
            # -------------------------------
            pad = int(0.15 * bw)
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + bw + pad)
            y2 = min(h, y + bh + pad)

            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue

            # -------------------------------
            # Preprocessing (CORRECT)
            # -------------------------------
            gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            face_img = cv2.resize(gray, (64, 64))
            face_img = face_img / 255.0
            face_img = face_img.reshape(1, 64, 64, 1)

            # -------------------------------
            # Emotion Prediction + Smoothing
            # -------------------------------
            preds = model.predict(face_img, verbose=0)[0]

            # Map 7-class model → 5-class output
            mapped_preds = np.array([
                preds[0],                # Angry
                preds[3],                # Happy
                preds[6],                # Neutral
                preds[4],                # Sad
                preds[5]                 # Surprise
            ])

            emotion_buffer.append(mapped_preds)
            avg_preds = np.mean(emotion_buffer, axis=0)

            emotion = emotion_labels[np.argmax(avg_preds)]
            confidence = np.max(avg_preds) * 100

            # -------------------------------
            # Draw Results
            # -------------------------------
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{emotion} ({confidence:.1f}%)",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

    cv2.imshow("Accurate Facial Emotion Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()

