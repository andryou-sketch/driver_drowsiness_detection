"""UI and runtime helper functions."""

from __future__ import annotations

import time
from typing import Iterable

import cv2 # pyright: ignore[reportMissingImports]
import numpy as np # pyright: ignore[reportMissingImports]


class FPSCounter:
    def __init__(self) -> None:
        self.last = time.monotonic()
        self.value = 0.0

    def update(self) -> float:
        now = time.monotonic()
        delta = now - self.last
        self.last = now
        if delta > 0:
            self.value = 0.9 * self.value + 0.1 * (1.0 / delta)
        return self.value


def put_text(frame: np.ndarray, text: str, x: int, y: int, color=(255, 255, 255), scale=0.62, thickness=2) -> None:
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_panel(frame: np.ndarray, lines: Iterable[str], warning: bool = False) -> None:
    height, width = frame.shape[:2]
    panel_width = min(470, width - 20)
    panel_height = 245 if not warning else 315
    overlay = frame.copy()
    color = (20, 20, 120) if warning else (20, 20, 20)
    cv2.rectangle(overlay, (10, 10), (panel_width, panel_height), color, -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    y = 42
    for line in lines:
        put_text(frame, line, 25, y, (255, 255, 255), 0.62, 2)
        y += 28
    if warning:
        cv2.rectangle(frame, (10, panel_height + 8), (panel_width, panel_height + 78), (0, 0, 220), -1)
        put_text(frame, "!!! DROWSINESS DETECTED !!!", 24, panel_height + 38, (255, 255, 255), 0.62, 2)
        put_text(frame, "!!! PLEASE WAKE UP !!!", 24, panel_height + 66, (255, 255, 255), 0.62, 2)


def draw_face_box(frame: np.ndarray, bbox: tuple[int, int, int, int], color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
