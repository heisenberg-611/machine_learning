import cv2
import mediapipe as mp
import pygame
import numpy as np
import time

# =============================
# Initialize Audio
# =============================
pygame.mixer.init()

chords = ["Am", "Bm", "Cm", "Dm", "Em", "Fm", "Gm"]
sounds = {c: pygame.mixer.Sound(f"sounds/{c}.wav") for c in chords}

current_chord = "Am"

# =============================
# MediaPipe Hands
# =============================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# =============================
# Webcam
# =============================
cap = cv2.VideoCapture(0)

prev_right_y = None
STRUM_THRESHOLD = 35
STRUM_COOLDOWN = 0.25
last_strum_time = 0

# =============================
# Main Loop
# =============================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    left_wrist = None
    right_wrist = None

    if results.multi_hand_landmarks and results.multi_handedness:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            hand_label = results.multi_handedness[idx].classification[0].label
            wrist = hand_landmarks.landmark[0]

            x = int(wrist.x * w)
            y = int(wrist.y * h)

            if hand_label == "Left":
                left_wrist = (x, y)

                # -----------------------------
                # LEFT HAND → CHORD SELECTION
                # -----------------------------
                section = w // 7
                chord_index = min(x // section, 6)
                current_chord = chords[chord_index]

            else:
                right_wrist = (x, y)

    # =============================
    # VOLUME CONTROL
    # =============================
    volume = 0.5
    if left_wrist and right_wrist:
        dist = np.linalg.norm(
            np.array(left_wrist) - np.array(right_wrist)
        )
        volume = np.clip(dist / 400, 0.2, 1.0)

        sounds[current_chord].set_volume(volume)

    # =============================
    # STRUM DETECTION (RIGHT HAND)
    # =============================
    if right_wrist:
        if prev_right_y is not None:
            dy = right_wrist[1] - prev_right_y
            now = time.time()

            if abs(dy) > STRUM_THRESHOLD and now - last_strum_time > STRUM_COOLDOWN:
                sounds[current_chord].play()
                last_strum_time = now

        prev_right_y = right_wrist[1]

    # =============================
    # UI
    # =============================
    cv2.putText(
        frame,
        f"Chord: {current_chord}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        (0, 255, 0),
        3
    )

    cv2.putText(
        frame,
        f"Volume: {int(volume * 100)}%",
        (30, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (255, 255, 0),
        2
    )

    # Draw chord zones
    for i in range(1, 7):
        cv2.line(frame, (i * w // 7, 0), (i * w // 7, h), (80, 80, 80), 1)

    cv2.imshow("🎸 Two-Hand Air Guitar", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

