"""Face and facial-landmark detection using MediaPipe Face Mesh."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2 # pyright: ignore[reportMissingImports]
import mediapipe as mp # pyright: ignore[reportMissingImports]
import numpy as np # pyright: ignore[reportMissingImports]


@dataclass
class FaceResult:
    """Landmarks for one detected face, normalized to [0, 1]."""

    landmarks: np.ndarray
    bbox: Tuple[int, int, int, int]


class FaceDetector:
    """Reusable MediaPipe detector configured for real-time webcam frames."""

    def __init__(self, max_num_faces: int = 2, min_detection_confidence: float = 0.55,
                 min_tracking_confidence: float = 0.55) -> None:
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_num_faces,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, frame_bgr: np.ndarray) -> List[FaceResult]:
        """Return detected faces. The largest face is normally the driver."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return []

        height, width = frame_bgr.shape[:2]
        faces: List[FaceResult] = []
        for face in result.multi_face_landmarks:
            points = np.array([(p.x, p.y, p.z) for p in face.landmark], dtype=np.float32)
            x1 = max(0, int(points[:, 0].min() * width))
            y1 = max(0, int(points[:, 1].min() * height))
            x2 = min(width - 1, int(points[:, 0].max() * width))
            y2 = min(height - 1, int(points[:, 1].max() * height))
            faces.append(FaceResult(points, (x1, y1, x2, y2)))
        return faces

    @staticmethod
    def largest_face(faces: List[FaceResult]) -> Optional[FaceResult]:
        if not faces:
            return None
        return max(faces, key=lambda item: (item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1]))

    def draw_landmarks(self, frame_bgr: np.ndarray, face: FaceResult, indices: tuple[int, ...]) -> None:
        height, width = frame_bgr.shape[:2]
        for index in indices:
            if index >= len(face.landmarks):
                continue
            x = int(face.landmarks[index, 0] * width)
            y = int(face.landmarks[index, 1] * height)
            cv2.circle(frame_bgr, (x, y), 2, (0, 220, 255), -1)

    def close(self) -> None:
        self._mesh.close()
