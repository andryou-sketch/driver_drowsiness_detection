"""Driver Drowsiness Detection - real-time OpenCV application."""

from __future__ import annotations

import sys
import time

import cv2 # pyright: ignore[reportMissingImports]

import config
from alarm import Alarm
from drowsiness_detector import EyeAnalyzer
from face_detector import FaceDetector
from head_pose import HeadPoseEstimator
from utils import FPSCounter, draw_face_box, draw_panel, put_text


def open_camera() -> cv2.VideoCapture | None:
    camera = cv2.VideoCapture(config.CAMERA_INDEX)
    if not camera.isOpened():
        camera.release()
        return None
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)
    return camera


def main() -> int:
    camera = open_camera()
    if camera is None:
        print("ERROR: Camera could not be opened. Check permissions and CAMERA_INDEX in config.py.", file=sys.stderr)
        return 1

    detector = FaceDetector(max_num_faces=config.MAX_FACE_COUNT)
    eyes = EyeAnalyzer()
    pose_estimator = HeadPoseEstimator()
    alarm = Alarm(config.ALARM_FILE, config.ALARM_ENABLED, config.ALARM_REPEAT_SECONDS)
    fps = FPSCounter()
    previous_status = "AWAKE"
    last_face_time = time.monotonic()

    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("WARNING: Camera frame unavailable.", file=sys.stderr)
                continue
            frame = cv2.flip(frame, 1)
            faces = detector.detect(frame)
            face = detector.largest_face(faces)
            now = time.monotonic()

            if face is None:
                if now - last_face_time > config.CLOSED_EYE_SECONDS:
                    alarm.stop()
                lines = ["DRIVER DROWSINESS DETECTION", "", "NO FACE DETECTED", "", "Q: Quit   R: Reset   A: Alarm"]
                draw_panel(frame, lines)
            else:
                last_face_time = now
                state = eyes.update(face.landmarks, now)
                head = pose_estimator.estimate(face.landmarks, frame.shape)
                warning = state.status == "DROWSY"
                if state.alarm_required:
                    alarm.start()
                else:
                    alarm.stop()
                color = (0, 0, 255) if warning else (0, 210, 0)
                draw_face_box(frame, face.bbox, color)
                if config.SHOW_LANDMARKS:
                    detector.draw_landmarks(frame, face, tuple(config.LEFT_EYE) + tuple(config.RIGHT_EYE))
                lines = [
                    "DRIVER DROWSINESS DETECTION",
                    "",
                    f"Status: {state.status}",
                    f"Eye Status: {state.eye_status}",
                    f"EAR: {state.ear:.3f}",
                    f"Blink Count: {state.blink_count}",
                    f"Blink Frequency: {state.blink_frequency:.1f}/min",
                    f"Head: {head.label}",
                    f"Drowsiness Score: {state.score:.0f}%",
                    f"Alarm: {'ON' if alarm.enabled and state.alarm_required else 'OFF'}",
                    "",
                    "Q: Quit   R: Reset blinks   A: Toggle alarm",
                ]
                draw_panel(frame, lines, warning=warning)
                if warning:
                    put_text(frame, "CLOSE EYES: {:.1f}s".format(state.closed_duration), 25, 405, (0, 0, 255), 0.72, 2)

                previous_status = state.status

            put_text(frame, f"FPS: {fps.update():.1f}", max(20, frame.shape[1] - 135), 32, (0, 255, 255), 0.55, 2)
            cv2.imshow(config.WINDOW_TITLE, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == ord("Q"):
                break
            if key == ord("r") or key == ord("R"):
                eyes.reset_blinks()
            if key == ord("a") or key == ord("A"):
                alarm.set_enabled(not alarm.enabled)
    except KeyboardInterrupt:
        pass
    finally:
        alarm.stop()
        detector.close()
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
