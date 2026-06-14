# 🚗 Driver Drowsiness Detection System

Real-time drowsiness detection using Eye Aspect Ratio (EAR) algorithm with MediaPipe — runs fully offline.

## Demo
![EAR Explanation](ear_explanation.png)
![EAR Simulation](ear_simulation.png)

## How It Works
1. MediaPipe detects 468 facial landmarks in real-time
2. EAR calculated from 6 eye landmark points per eye
3. EAR < 0.25 for 20+ frames → DROWSY alert triggered
4. Audio beep + red screen fires automatically

## EAR Formula
EAR = (||p2-p6|| + ||p3-p5||) / (2 × ||p1-p4||)
- Open eye ≈ 0.30 | Closed eye ≈ 0.05 | Threshold: 0.25

## Tech Stack
Python • OpenCV • MediaPipe • SciPy • Pygame • NumPy

## Run
```bash
conda activate ai_projects
python drowsiness_detector.py
```

## Applications
- Truck & bus driver safety
- Aviation pilot monitoring
- Anti-sleep driving apps

## Author
Ayesha Khan — AI Student, Faisalabad Pakistan
