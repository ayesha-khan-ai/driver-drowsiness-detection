import cv2
import numpy as np
from scipy.spatial import distance
import pygame
import time
import mediapipe as mp
import urllib.request
import os

# ─── Pygame beep ─────────────────────────────────────
pygame.mixer.init()

def generate_beep():
    sample_rate = 44100
    duration    = 0.5
    frequency   = 880
    n           = int(duration * sample_rate)
    arr         = np.zeros((n, 2), dtype=np.int16)
    t           = np.linspace(0, duration, n)
    wave        = (32767 * np.sin(2 * np.pi * frequency * t)).astype(np.int16)
    arr[:, 0]   = wave
    arr[:, 1]   = wave
    return pygame.sndarray.make_sound(arr)

alert_sound = generate_beep()

# ─── Eye indices ─────────────────────────────────────
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

EAR_THRESHOLD  = 0.25
CONSEC_FRAMES  = 20
ALERT_COOLDOWN = 3.0

frame_counter   = 0
alert_count     = 0
last_alert_time = 0
session_start   = time.time()
ear_history     = []

def eye_aspect_ratio(landmarks, indices, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h))
           for i in indices]
    A = distance.euclidean(pts[1], pts[5])
    B = distance.euclidean(pts[2], pts[4])
    C = distance.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C)

def draw_eye(frame, landmarks, indices, w, h, color):
    pts = np.array([(int(landmarks[i].x * w), int(landmarks[i].y * h))
                    for i in indices])
    for pt in pts:
        cv2.circle(frame, tuple(pt), 2, color, -1)
    cv2.polylines(frame, [pts], True, color, 1)

def draw_ui(frame, ear, fc, ac, status, elapsed):
    fh, fw = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (fw, 85), (15, 15, 15), -1)
    cv2.addWeighted(ov, 0.75, frame, 0.25, 0, frame)

    ec = (0, 255, 0) if ear > EAR_THRESHOLD else (0, 0, 255)
    cv2.putText(frame, f"EAR: {ear:.3f}", (20, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, ec, 2)

    bar_x, bar_y, bar_w, bar_h = 20, 48, 180, 10
    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x+bar_w, bar_y+bar_h), (50,50,50), -1)
    fill = int(min(ear / 0.5, 1.0) * bar_w)
    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x+fill, bar_y+bar_h), ec, -1)
    tx = bar_x + int((EAR_THRESHOLD / 0.5) * bar_w)
    cv2.line(frame, (tx, bar_y-3), (tx, bar_y+bar_h+3), (0,255,255), 2)

    cv2.putText(frame, f"Closed: {fc}/{CONSEC_FRAMES}   Alerts: {ac}",
                (215, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

    m, s = int(elapsed // 60), int(elapsed % 60)
    cv2.putText(frame, f"{m:02d}:{s:02d}", (fw-90, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 1)

    if status == "DROWSY":
        ov2 = frame.copy()
        cv2.rectangle(ov2, (0, 0), (fw, fh), (0, 0, 160), -1)
        cv2.addWeighted(ov2, 0.18, frame, 0.82, 0, frame)
        cv2.putText(frame, "DROWSINESS ALERT!",
                    (fw//2 - 210, fh//2 - 10),
                    cv2.FONT_HERSHEY_DUPLEX, 1.3, (0, 0, 255), 3)
        cv2.putText(frame, "Please take a break!",
                    (fw//2 - 175, fh//2 + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 255), 2)
        cv2.putText(frame, "DROWSY", (fw-150, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
    elif status == "AWAKE":
        cv2.putText(frame, "AWAKE", (fw-130, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "NO FACE", (fw-150, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 165, 255), 2)

    cv2.putText(frame, "Press Q to quit", (20, fh - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130, 130, 130), 1)

# ─── Download model ───────────────────────────────────
MODEL_PATH = "face_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading model (~29MB)...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        MODEL_PATH
    )
    print("Model ready!")

# ─── MediaPipe setup ─────────────────────────────────
BaseOptions           = mp.tasks.BaseOptions
FaceLandmarker        = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# ─── Camera — index 1 (Mac built-in) ─────────────────
print("Opening camera...")
cap = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    print("Index 1 failed, trying 0...")
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Warm up — pehle 20 frames skip karo
print("Warming up camera...")
for _ in range(20):
    cap.read()
    time.sleep(0.05)

print("Starting — press Q to quit\n")

# ─── Main loop ────────────────────────────────────────
with FaceLandmarker.create_from_options(options) as detector:
    while True:
        ret, frame = cap.read()

        if not ret or frame is None or frame.size == 0:
            time.sleep(0.05)
            continue

        frame   = cv2.flip(frame, 1)
        fh, fw  = frame.shape[:2]
        elapsed = time.time() - session_start

        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_img)

        if result.face_landmarks:
            lm = result.face_landmarks[0]

            left_ear  = eye_aspect_ratio(lm, LEFT_EYE,  fw, fh)
            right_ear = eye_aspect_ratio(lm, RIGHT_EYE, fw, fh)
            ear       = (left_ear + right_ear) / 2.0
            ear_history.append(ear)

            color = (0, 255, 0) if ear > EAR_THRESHOLD else (0, 0, 255)
            draw_eye(frame, lm, LEFT_EYE,  fw, fh, color)
            draw_eye(frame, lm, RIGHT_EYE, fw, fh, color)

            if ear < EAR_THRESHOLD:
                frame_counter += 1
            else:
                frame_counter = 0

            if frame_counter >= CONSEC_FRAMES:
                status = "DROWSY"
                now = time.time()
                if now - last_alert_time > ALERT_COOLDOWN:
                    alert_sound.play()
                    alert_count    += 1
                    last_alert_time = now
                    print(f"[ALERT #{alert_count}] at {elapsed:.1f}s")
            else:
                status = "AWAKE"

            draw_ui(frame, ear, frame_counter, alert_count, status, elapsed)
        else:
            draw_ui(frame, 0.0, frame_counter, alert_count, "NO FACE", elapsed)

        cv2.imshow("Driver Drowsiness Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# ─── Summary ─────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()

total = time.time() - session_start
print(f"\n{'='*40}")
print(f"  Session:  {total/60:.1f} minutes")
print(f"  Alerts:   {alert_count}")
if ear_history:
    print(f"  Avg EAR:  {np.mean(ear_history):.3f}")
    print(f"  Min EAR:  {np.min(ear_history):.3f}")
print(f"{'='*40}")