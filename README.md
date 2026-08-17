# Driver Drowsiness Detection Using Computer Vision

## PART 1 — Project Overview

This project is a real-time academic Computer Vision application that monitors a driver through a webcam. It uses MediaPipe Face Mesh landmarks and OpenCV to estimate eye openness, count blinks, detect prolonged eye closure, estimate head orientation, calculate a transparent drowsiness score, and activate an audible warning.

هذا المشروع تطبيق أكاديمي للرؤية الحاسوبية يعمل في الزمن الحقيقي. يراقب السائق عبر كاميرا الويب، ويستخدم معالم الوجه من MediaPipe وOpenCV لقياس انفتاح العينين، وعدّ الرمشات، واكتشاف إغلاق العينين لفترة طويلة، وتقدير اتجاه الرأس، وحساب درجة نعاس مفهومة، وتشغيل إنذار صوتي.

> **Safety notice:** This is an academic prototype, not a certified automotive safety system. It must not replace driver attention or vehicle safety equipment.

## PART 2 — Project Architecture

The application is divided into independent modules. `FaceDetector` extracts facial landmarks; `EyeAnalyzer` calculates EAR and maintains blink and closure state; `HeadPoseEstimator` uses `solvePnP`; `Alarm` provides non-blocking audio; and `main.py` coordinates camera capture, UI, keyboard input, and cleanup.

```text
Webcam -> OpenCV frame -> MediaPipe Face Mesh
                         |-> EyeAnalyzer -> EAR, blinks, status, score
                         |-> HeadPoseEstimator -> NORMAL/LEFT/RIGHT/UP/DOWN
                         |-> OpenCV UI + Alarm
```

## PART 3 — File Structure

```text
driver_drowsiness_detection/
├── main.py
├── config.py
├── drowsiness_detector.py
├── face_detector.py
├── head_pose.py
├── alarm.py
├── utils.py
├── requirements.txt
├── README.md
├── assets/
│   └── alarm.wav              # optional; the program has safe fallbacks
└── screenshots/
```

## PART 4 — Installation

Use Python 3.10 or newer. Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The `alarm.wav` file is optional. On Windows the application uses `winsound`; on systems with pygame it tries the supplied WAV file; otherwise it prints a terminal alert without crashing.

## PART 5 — How to Run

```bash
python main.py
```

Press `Q` to quit, `R` to reset the blink counter, and `A` to enable or disable the alarm. If the camera cannot be opened, change `CAMERA_INDEX` in `config.py` or check operating-system camera permissions.

## PART 6 — How the Algorithm Works

### Eye Aspect Ratio (EAR)

For six points around an eye, the implementation uses:

```text
EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
```

The horizontal distance is the eye width and the two vertical distances describe eye height. An open eye generally has a higher EAR; a closed eye has a lower EAR. `EAR_THRESHOLD` is configurable and should be calibrated for the camera, face distance, glasses, and lighting.

### Blink Detection

When EAR falls below the threshold, a closure timer begins. When the eye opens again, a short closure between `BLINK_MIN_DURATION` and `BLINK_MAX_DURATION` is counted as a blink. The displayed frequency is the number of recent blinks normalized to a 60-second window.

### Drowsiness Detection

A brief closure is classified as `TIRED` and does not trigger the alarm. If both eyes remain below the configured threshold for at least `CLOSED_EYE_SECONDS`, the state becomes `DROWSY`, the score rises, and the alarm starts. Opening the eyes stops the alarm and resets the closure timer.

### Head Pose

Six facial landmarks are mapped to a simple 3D face model. OpenCV `solvePnP` estimates the rotation, and the resulting yaw and pitch angles are compared with configurable thresholds. The label is `NORMAL`, `LEFT`, `RIGHT`, `UP`, or `DOWN`.

### Drowsiness Score

The score is intentionally interpretable rather than a trained medical classifier. It combines the normalized eye-closure duration and low EAR. A person with open eyes receives a reduced score; prolonged closure reaches 100 percent. Future versions can add yawning, distraction, temporal filtering, or a trained model.

## PART 7 — Configuration

Adjust values only in `config.py`:

| Setting | Meaning | Default |
|---|---|---:|
| `EAR_THRESHOLD` | Boundary between open and closed eyes | `0.25` |
| `CLOSED_EYE_SECONDS` | Closure duration before DROWSY | `2.0` |
| `BLINK_MIN_DURATION` | Minimum closure counted as a blink | `0.05` |
| `BLINK_MAX_DURATION` | Maximum closure counted as a normal blink | `0.80` |
| `CAMERA_INDEX` | OpenCV camera index | `0` |
| `YAW_THRESHOLD` | Left/right head threshold in degrees | `18.0` |
| `PITCH_THRESHOLD` | Up/down head threshold in degrees | `15.0` |

## PART 8 — Testing Procedure

1. Look at the camera with open eyes. Expected result: `Status: AWAKE`.
2. Blink normally. Expected result: `Blink Count` increases.
3. Close your eyes briefly. Expected result: no alarm and usually `TIRED` or `AWAKE` after reopening.
4. Keep your eyes closed longer than `CLOSED_EYE_SECONDS`. Expected result: `DROWSINESS DETECTED` and `Alarm: ON`.
5. Turn left and right. Expected result: `Head: LEFT` or `Head: RIGHT` after calibration.
6. Look up and down. Expected result: `Head: UP` or `Head: DOWN`.
7. Move out of frame. Expected result: `NO FACE DETECTED`, with no application crash.
8. Press `A` and verify that the alarm can be disabled; press `R` and verify the blink counter resets.

## PART 9 — Troubleshooting and Limitations

Poor lighting, strong reflections, dark sunglasses, extreme head angles, partial occlusion, camera latency, and multiple faces can reduce accuracy. The largest detected face is treated as the driver. The pose thresholds are approximate and should be calibrated. A webcam-based EAR system cannot reliably diagnose fatigue, illness, or impairment. Audio output depends on the operating system and available audio devices.

If MediaPipe fails to install, use a supported 64-bit Python version and upgrade pip. If the display window fails on a headless machine, run the application on a desktop session with GUI access.

## PART 10 — Academic Explanation / الشرح الأكاديمي

**What is driver drowsiness detection?** It is the use of sensors or computer vision to identify visual indicators of reduced alertness. In this project, the indicators are eye closure, blink behavior, and head orientation.

**كيف تستخدم الرؤية الحاسوبية؟** تحوّل الكاميرا الإطارات إلى صور، ثم يبحث MediaPipe عن وجه السائق ويحدد نقاطًا مرجعية حول العينين والأنف والفم والذقن. بعد ذلك تُستخدم هذه النقاط في قياسات هندسية بدل الاعتماد على صورة خام فقط.

**What are facial landmarks?** They are indexed points describing stable regions of a face. MediaPipe Face Mesh provides a dense set of normalized coordinates that can be tracked efficiently from frame to frame.

**ما هو EAR؟** هو نسبة بين الارتفاع الرأسي للعين والعرض الأفقي لها. عندما تُغلق العين يقل الارتفاع بينما يبقى العرض نسبيًا أكبر، ولذلك تنخفض قيمة EAR. لا توجد قيمة واحدة مثالية لكل الكاميرات، ولهذا وضعت القيمة في `config.py`.

**How are blink and prolonged closure separated?** A short below-threshold interval is a blink. A longer interval starts as `TIRED`, then becomes `DROWSY` after the configured duration. This temporal rule prevents an alarm for every normal blink.

**كيف يتم تقدير وضعية الرأس؟** تُطابق ست نقاط ثنائية الأبعاد مع نموذج تقريبي ثلاثي الأبعاد للوجه، ثم يحل `solvePnP` اتجاه الدوران. تُحوّل الزوايا إلى تسميات سهلة العرض مثل LEFT وRIGHT وDOWN.

**Limitations and future work.** The prototype should be extended with yawning detection, facial-expression analysis, phone-use detection, driver-distraction classification, multiple-camera support, GPS or emergency integrations, infrared night cameras, and a validated machine-learning model. Such additions require separate privacy, safety, and evaluation procedures.

## PART 11 — Final Checklist

- All modules are complete and connected.
- Configuration values are centralized.
- Camera failure and missing-face cases are handled.
- EAR, blink counting, closure duration, head pose, score, UI, alarm, and keyboard controls are implemented.
- Missing audio does not terminate the program.
- `Q` exits cleanly and releases the camera.
- The project is an academic prototype and requires real-world validation before any safety-critical use.
