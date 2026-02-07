import cv2
import mediapipe as mp
import numpy as np

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(refine_landmarks=True)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

def dist(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    expression = "Neutral"

    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            h, w, _ = frame.shape
            lm = face_landmarks.landmark

            # Key landmarks
            mouth_left = (int(lm[61].x * w), int(lm[61].y * h))
            mouth_right = (int(lm[291].x * w), int(lm[291].y * h))
            mouth_top = (int(lm[13].x * w), int(lm[13].y * h))
            mouth_bottom = (int(lm[14].x * w), int(lm[14].y * h))

            mouth_width = dist(mouth_left, mouth_right)
            mouth_height = dist(mouth_top, mouth_bottom)

            if mouth_height / mouth_width > 0.35:
                expression = "Surprised 😮"
            elif mouth_width > 110:
                expression = "Happy 😊"
            elif mouth_height < 15:
                expression = "Angry 😠"
            else:
                expression = "Neutral 😐"

            mp_draw.draw_landmarks(
                frame, face_landmarks, mp_face.FACEMESH_TESSELATION,
                landmark_drawing_spec=None
            )

    cv2.putText(frame, expression, (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    cv2.imshow("Facial Expression Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

