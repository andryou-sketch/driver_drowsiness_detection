"""Basic head-pose estimation from MediaPipe landmarks and OpenCV solvePnP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2 # pyright: ignore[reportMissingImports]
import numpy as np # pyright: ignore[reportMissingImports]

import config


@dataclass
class HeadPose:
    label: str = "NORMAL"
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0


class HeadPoseEstimator:
    """Estimate yaw, pitch, and roll using six stable facial landmarks."""

    def estimate(self, landmarks: np.ndarray, frame_shape: Tuple[int, int, int]) -> HeadPose:
        height, width = frame_shape[:2]
        ids = config.POSE_LANDMARKS
        image_points = np.array([
            self._pixel(landmarks[ids["nose"]], width, height),
            self._pixel(landmarks[ids["chin"]], width, height),
            self._pixel(landmarks[ids["left_eye_corner"]], width, height),
            self._pixel(landmarks[ids["right_eye_corner"]], width, height),
            self._pixel(landmarks[ids["left_mouth"]], width, height),
            self._pixel(landmarks[ids["right_mouth"]], width, height),
        ], dtype=np.float64)
        model_points = np.array([
            (0.0, 0.0, 0.0),
            (0.0, -63.6, -12.5),
            (-43.3, 32.7, -26.0),
            (43.3, 32.7, -26.0),
            (-28.9, -28.9, -24.1),
            (28.9, -28.9, -24.1),
        ], dtype=np.float64)
        focal = float(width)
        camera_matrix = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float64)
        distortion = np.zeros((4, 1), dtype=np.float64)
        try:
            ok, rotation_vec, _ = cv2.solvePnP(model_points, image_points, camera_matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                return HeadPose()
            rotation_matrix, _ = cv2.Rodrigues(rotation_vec)
            angles, *_ = cv2.RQDecomp3x3(rotation_matrix)
            pitch, yaw, roll = (float(angles[0]), float(angles[1]), float(angles[2]))
        except cv2.error:
            return HeadPose()

        if yaw < -config.YAW_THRESHOLD:
            label = "LEFT"
        elif yaw > config.YAW_THRESHOLD:
            label = "RIGHT"
        elif pitch < -config.PITCH_THRESHOLD:
            label = "DOWN"
        elif pitch > config.PITCH_THRESHOLD:
            label = "UP"
        else:
            label = "NORMAL"
        return HeadPose(label, yaw, pitch, roll)

    @staticmethod
    def _pixel(point: np.ndarray, width: int, height: int) -> tuple[float, float]:
        return float(point[0] * width), float(point[1] * height)
