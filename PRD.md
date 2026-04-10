# Product Requirements Document
## Drowsiness Detection System

**Version:** 1.0  
**Date:** 2026-04-10  
**Author:** sanjay surya kannathasan
**License:** MIT  
**Repository:** Drowsiness_Detection

---

## 1. Product Overview

A real-time driver drowsiness detection system using classical computer vision techniques. The system monitors a live webcam feed, tracks eye closure via facial landmark detection, and triggers a visual alert when sustained drowsiness is detected. No deep learning training is required — it runs entirely on pre-trained models.

---

## 2. Problem Statement

Driver fatigue is a leading cause of road accidents globally. Long-distance driving, late-night driving, or monotonous routes cause eye closure patterns that precede sleep. This system detects those patterns in real time and alerts the driver before an accident occurs.

---

## 3. Application Summary

| Attribute | Value |
|-----------|-------|
| Language | Python 2.7+ (Python 3.x compatible) |
| Input | Webcam (live video stream, device ID `0`) |
| Output | Annotated OpenCV window with alert overlay |
| Model Type | Pre-trained dlib facial landmark predictor |
| Processing | Real-time frame-by-frame, CPU only |
| Interface | OpenCV imshow window (press `q` to exit) |
| Entry Points | `Drowsiness_Detection.py` / `drownsiness_detection.ipynb` |

---

## 4. Use Cases

### Primary
- **Driver fatigue monitoring** — detect sustained eye closure during vehicle operation and warn the driver before microsleep onset

### Secondary (potential extensions)
- Student attention monitoring during online classes
- Worker fatigue detection in security/monitoring/inspection roles
- Sleep disorder research (logging closure events)
- Fleet vehicle safety systems
- IoT/embedded deployment with attached camera module

---

## 5. Detection Pipeline

```
WEBCAM INPUT (cv2.VideoCapture(0))
        │
        ▼
  Capture Frame
        │
        ▼
  Resize to width=450px          (imutils.resize)
        │
        ▼
  Convert to Grayscale           (cv2.cvtColor → COLOR_BGR2GRAY)
        │
        ▼
  Face Detection                 (dlib HOG + Linear SVM detector)
        │
        ├── No face detected → skip frame, reset flag
        │
        ▼
  Facial Landmark Prediction     (dlib shape_predictor — 68 points)
        │
        ▼
  Extract Eye Coordinates
  ├── Left eye  → landmark points 36–41
  └── Right eye → landmark points 42–47
        │
        ▼
  Calculate Eye Aspect Ratio (EAR)
  ├── EAR_left  = (A + B) / (2 × C)
  ├── EAR_right = (A + B) / (2 × C)
  └── EAR_avg   = (EAR_left + EAR_right) / 2
        │
        ▼
  Draw eye contours on frame     (cv2.drawContours — green)
        │
        ▼
  Threshold Check: EAR < 0.25?
  ├── YES → flag += 1
  │    └── flag >= 20 → ALERT (red text overlay top + bottom)
  └── NO  → flag = 0 (reset)
        │
        ▼
  Display Frame                  (cv2.imshow)
        │
        ▼
  Key Input Check                (cv2.waitKey(1) — press 'q' to exit)
```

---

## 6. Models

### Face Detection Model
| Property | Value |
|----------|-------|
| Algorithm | Histogram of Oriented Gradients (HOG) + Linear SVM |
| Library | dlib |
| Method | `dlib.get_frontal_face_detector()` |
| Input | Grayscale video frame |
| Output | Bounding rectangles for detected faces |
| Training | Pre-trained (dlib standard) |

### Facial Landmark Model
| Property | Value |
|----------|-------|
| Model File | `models/shape_predictor_68_face_landmarks.dat` |
| File Size | 96 MB |
| Library | dlib |
| Method | `dlib.shape_predictor()` |
| Output | 68 (x, y) facial keypoints |
| Training | Pre-trained on annotated face datasets |
| Relevant Points | 36–41 (left eye), 42–47 (right eye) |

---

## 7. Methods & Algorithms

### Eye Aspect Ratio (EAR)
The core detection method based on the paper *"Real-Time Eye Blink Detection using Facial Landmarks"* by Soukupová and Čech.

```
Given 6 eye landmark points (p1–p6):

A = euclidean_distance(p2, p6)   # top-left to bottom-left vertical
B = euclidean_distance(p3, p5)   # top-right to bottom-right vertical
C = euclidean_distance(p1, p4)   # horizontal width (left to right corner)

EAR = (A + B) / (2.0 × C)
```

- When eye is **open**: EAR ≈ 0.3
- When eye is **closed**: EAR approaches 0.0
- **Alert threshold**: EAR < 0.25

### Temporal Continuity Check
Prevents false positives from normal blinks (which last ~150–400ms).

```
if EAR < thresh:
    flag += 1
    if flag >= frame_check:
        TRIGGER ALERT
else:
    flag = 0
```

Requires **20 consecutive frames** of closed eyes before alerting. At ~15 FPS, this is approximately 1.3 seconds of sustained closure.

---

## 8. Configuration Parameters

| Parameter | Variable | Default | Effect |
|-----------|----------|---------|--------|
| EAR threshold | `thresh` | `0.25` | Lower = more sensitive to closure |
| Frame check count | `frame_check` | `20` | Lower = faster alert; higher = fewer false positives |
| Frame width | — | `450 px` | Smaller = faster processing |
| Video source | — | `0` | Webcam device index |

---

## 9. Output

### Visual Output (OpenCV Window — "Frame")
- Live annotated webcam feed
- Green contour lines drawn around detected eyes
- On alert: red text overlaid at top and bottom of frame:
  ```
  ****************ALERT!****************
  ```

### No current support for:
- Audio alarm
- Event logging / CSV output
- Push notifications
- REST API endpoint

---

## 10. Dependencies

| Library | Purpose |
|---------|---------|
| `opencv-python` (`cv2`) | Frame capture, image processing, display |
| `dlib` | Face detection + 68-point landmark prediction |
| `imutils` | Resize utility |
| `scipy` | `euclidean` distance calculation |

No `requirements.txt` present. Manual installation required.

---

## 11. File Structure

```
Drowsiness_Detection-master/
├── Drowsiness_Detection.py          # Main script (57 lines)
├── drownsiness_detection.ipynb      # Jupyter notebook (same logic)
├── models/
│   └── shape_predictor_68_face_landmarks.dat   # 96MB pre-trained model
├── assets/
│   ├── eye1.jpg                     # Eye landmark diagram
│   ├── eye2.png                     # EAR math visualization
│   └── eye3.jpg                     # Summary diagram
├── readme.md
└── LICENSE.txt
```

---

## 12. Known Limitations

| Limitation | Impact |
|-----------|--------|
| No audio alert | Driver must see screen to notice alert |
| No event logging | No history of drowsy episodes |
| Lighting dependent | Poor lighting causes missed detections |
| Single-face only | Cannot monitor multiple people simultaneously |
| Glasses/sunglasses not handled | May fail with occlusion |
| Extreme head angles | HOG detector degrades past ~30° rotation |
| Hardcoded EAR threshold | May not generalize across all users |
| No calibration step | Fixed 0.25 threshold vs. per-user baseline |
| CPU-only, no GPU | May run slow on low-end hardware |

---

## 13. Potential Enhancements

- Add audio alarm (`pygame` or `playsound`) on alert trigger
- Log drowsy events to CSV with timestamps
- Calibrate EAR threshold per user during session start
- Replace HOG detector with MTCNN or RetinaFace for better angle robustness
- Add PERCLOS metric (percentage of eye closure over time) for richer signal
- Package as installable CLI with `requirements.txt` + `setup.py`
- Add head pose estimation to detect nodding (chin drop)
- Add REST API or websocket for integration with vehicle systems

---

## 14. Running the System

```bash
# Install dependencies
pip install opencv-python dlib imutils scipy

# Run
python Drowsiness_Detection.py

# Exit
Press 'q'
```


