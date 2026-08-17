"""Central configuration for Driver Drowsiness Detection."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ALARM_FILE = PROJECT_ROOT / "assets" / "alarm.wav"

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 30

EAR_THRESHOLD = 0.25
CLOSED_EYE_SECONDS = 2.0
BLINK_MIN_DURATION = 0.05
BLINK_MAX_DURATION = 0.80
BLINK_HISTORY_SECONDS = 60.0

# Head-pose thresholds in degrees.
YAW_THRESHOLD = 18.0
PITCH_THRESHOLD = 15.0

# Alarm and UI settings.
ALARM_ENABLED = True
ALARM_REPEAT_SECONDS = 1.0
WINDOW_TITLE = "Driver Drowsiness Detection"
SHOW_LANDMARKS = True
MAX_FACE_COUNT = 2

# MediaPipe landmark indices: left/right eye contours and pose points.
LEFT_EYE = (362, 385, 387, 263, 373, 380)
RIGHT_EYE = (33, 160, 158, 133, 153, 144)
POSE_LANDMARKS = {
    "nose": 1,
    "chin": 152,
    "left_eye_corner": 263,
    "right_eye_corner": 33,
    "left_mouth": 287,
    "right_mouth": 57,
}
