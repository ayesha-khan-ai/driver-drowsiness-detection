import cv2
import mediapipe.python.solutions.face_mesh as face_mesh
import mediapipe.python.solutions.drawing_utils as drawing_utils
import numpy as np
from scipy.spatial import distance
import pygame
import time

# ─── Alert sound setup ───────────────────────────────
pygame.mixer.init()

def generate_beep():
    """Beep sound generate karo without external file"""
    sample_rate = 44100
    duration = 0.5
    frequency = 880
    frames = int(duration * sample_rate)
    arr = np.zeros((frames, 2), dtype=np.int16)
    t = np.linspace(0, duration, frames)
    wave = (32767 * np.sin(2 * np.pi * frequency * t)).astype(np.int16)
    arr[:, 0] = wave
    arr[:, 1] = wave
    sound = pygame.sndarray.make_sound(arr)
    return sound

alert_sound = generate_beep()

# ─── EAR Calculation ─────────────────────────────────
def eye_aspect_ratio(landmarks, eye_indices, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) 
           for i in eye_indices]
    A = distance.euclidean(pts[1], pts[5])
    B = distance.euclidean(pts[2], pts[4])
    C = distance.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C)

# ─── MediaPipe landmark indices for eyes ─────────────
# Left eye:  outer, top1, top2, inner, bot2, bot1
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

# ─── Thresholds ──────────────────────────────────────
EAR_THRESHOLD   = 0.25   # EAR isse neeche = closed
CONSEC_FRAMES   = 20     # kitne frames tak band rahe toh alert
ALERT_COOLDOWN  = 3.0    # seconds between alerts

# ─── State ───────────────────────────────────────────
frame_counter    = 0
alert_count      = 0
last_alert_time  = 0
session_start    = time.time()
ear_history      = []

# ─── MediaPipe setup ─────────────────────────────────
mp_face_mesh = face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ─── Webcam ──────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Driver Drowsiness Detection started!")
print("Press Q to quit\n")

def draw_eye_landmarks(frame, landmarks, eye_indices, w, h, color):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h))
           for i in eye_indices]
    for pt in pts:
        cv2.circle(frame, pt, 2, color, -1)
    hull = cv2.convexHull(np.array(pts))
    cv2.polylines(frame, [hull], True, color, 1)

def draw_dashboard(frame, ear, frame_counter, alert_count, status, elapsed):
    h, w = frame.shape[:2]
    
    # Dark panel — top
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    # EAR value
    ear_color = (0, 255, 0) if ear > EAR_THRESHOLD else (0, 0, 255)
    cv2.putText(frame, f"EAR: {ear:.3f}", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, ear_color, 2)
    
    # Threshold line indicator
    bar_x, bar_y, bar_w, bar_h = 20, 45, 200, 12
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (50,50,50), -1)
    fill = int(min(ear / 0.5, 1.0) * bar_w)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x+fill, bar_y+bar_h), ear_color, -1)
    thresh_x = bar_x + int((EAR_THRESHOLD / 0.5) * bar_w)
    cv2.line(frame, (thresh_x, bar_y-3), (thresh_x, bar_y+bar_h+3), (255,255,0), 2)
    
    # Frame counter
    cv2.putText(frame, f"Closed frames: {frame_counter}/{CONSEC_FRAMES}",
                (240, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,200,200), 1)
    
    # Alerts count
    cv2.putText(frame, f"Alerts: {alert_count}", (240, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,200,200), 1)
    
    # Session time
    mins = int(elapsed // 60)
    secs = int(elapsed % 60)
    cv2.putText(frame, f"Session: {mins:02d}:{secs:02d}", (w-180, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,200,200), 1)
    
    # Status badge
    if status == "DROWSY":
        # Full screen red flash
        alert_overlay = frame.copy()
        cv2.rectangle(alert_overlay, (0,0), (w,h), (0,0,180), -1)
        cv2.addWeighted(alert_overlay, 0.15, frame, 0.85, 0, frame)
        
        # Big alert text
        cv2.putText(frame, "DROWSINESS ALERT!", (w//2 - 220, h//2),
                    cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 0, 255), 3)
        cv2.putText(frame, "Please take a break!", (w//2 - 180, h//2 + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        
        cv2.putText(frame, "DROWSY", (w-160, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    elif status == "ALERT":
        cv2.putText(frame, "ALERT", (w-140, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "NO FACE", (w-160, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
    
    # Instructions
    cv2.putText(frame, "Press Q to quit", (20, h-15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,150), 1)

# ─── Main Loop ───────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        print("Webcam error!")
        break
    
    frame = cv2.flip(frame, 1)  # Mirror
    h, w = frame.shape[:2]
    elapsed = time.time() - session_start
    
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    
    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0].landmark
        
        left_ear  = eye_aspect_ratio(lm, LEFT_EYE,  w, h)
        right_ear = eye_aspect_ratio(lm, RIGHT_EYE, w, h)
        ear = (left_ear + right_ear) / 2.0
        ear_history.append(ear)
        
        # Draw eye landmarks
        color = (0, 255, 0) if ear > EAR_THRESHOLD else (0, 0, 255)
        draw_eye_landmarks(frame, lm, LEFT_EYE,  w, h, color)
        draw_eye_landmarks(frame, lm, RIGHT_EYE, w, h, color)
        
        # Drowsiness logic
        if ear < EAR_THRESHOLD:
            frame_counter += 1
        else:
            frame_counter = 0
        
        if frame_counter >= CONSEC_FRAMES:
            status = "DROWSY"
            now = time.time()
            if now - last_alert_time > ALERT_COOLDOWN:
                alert_sound.play()
                alert_count += 1
                last_alert_time = now
                print(f"[ALERT #{alert_count}] Drowsiness detected at {elapsed:.1f}s")
        else:
            status = "ALERT"
        
        draw_dashboard(frame, ear, frame_counter, alert_count, status, elapsed)
    else:
        draw_dashboard(frame, 0.0, frame_counter, alert_count, "NO FACE", elapsed)
    
    cv2.imshow("Driver Drowsiness Detection", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ─── Cleanup & Stats ─────────────────────────────────
cap.release()
cv2.destroyAllWindows()
face_mesh.close()

total_time = time.time() - session_start
print(f"\n{'='*45}")
print(f"  SESSION SUMMARY")
print(f"{'='*45}")
print(f"  Total session time: {total_time/60:.1f} minutes")
print(f"  Total alerts fired: {alert_count}")
if ear_history:
    print(f"  Average EAR:        {np.mean(ear_history):.3f}")
    print(f"  Min EAR recorded:   {np.min(ear_history):.3f}")
print(f"{'='*45}")