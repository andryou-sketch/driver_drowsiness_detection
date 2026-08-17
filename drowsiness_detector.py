"""Eye aspect ratio, blink tracking, and drowsiness state machine."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
from typing import Deque, Iterable, Tuple
import time

import numpy as np # pyright: ignore[reportMissingImports]

import config


@dataclass
class DrowsinessState:
    status: str = "AWAKE"
    eye_status: str = "UNKNOWN"
    ear: float = 0.0
    blink_count: int = 0
    blink_frequency: float = 0.0
    closed_duration: float = 0.0
    score: float = 0.0
    alarm_required: bool = False


@dataclass
class EyeAnalyzer:
    threshold: float = config.EAR_THRESHOLD
    closed_seconds: float = config.CLOSED_EYE_SECONDS
    min_blink_duration: float = config.BLINK_MIN_DURATION
    max_blink_duration: float = config.BLINK_MAX_DURATION
    history_seconds: float = config.BLINK_HISTORY_SECONDS
    state: DrowsinessState = field(default_factory=DrowsinessState)
    _closed_since: float | None = None
    _blink_start: float | None = None
    _blink_times: Deque[float] = field(default_factory=deque)

    @staticmethod
    def _distance(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a[:2] - b[:2]))

    @classmethod
    def eye_aspect_ratio(cls, points: np.ndarray, indices: Iterable[int]) -> float:
        i = tuple(indices)
        p = points[list(i)]
        horizontal = cls._distance(p[0], p[3])
        if horizontal < 1e-6:
            return 0.0
        vertical_1 = cls._distance(p[1], p[5])
        vertical_2 = cls._distance(p[2], p[4])
        return (vertical_1 + vertical_2) / (2.0 * horizontal)

    def reset_blinks(self) -> None:
        self.state.blink_count = 0
        self._blink_times.clear()

    def update(self, landmarks: np.ndarray, now: float | None = None) -> DrowsinessState:
        now = time.monotonic() if now is None else now
        left = self.eye_aspect_ratio(landmarks, config.LEFT_EYE)
        right = self.eye_aspect_ratio(landmarks, config.RIGHT_EYE)
        ear = (left + right) / 2.0
        closed = ear < self.threshold

        if closed and self._closed_since is None:
            self._closed_since = now
            self._blink_start = now
        elif not closed and self._closed_since is not None:
            duration = now - self._closed_since
            if self.min_blink_duration <= duration <= self.max_blink_duration:
                self.state.blink_count += 1
                self._blink_times.append(now)
            self._closed_since = None
            self._blink_start = None

        while self._blink_times and now - self._blink_times[0] > self.history_seconds:
            self._blink_times.popleft()

        closed_duration = 0.0 if self._closed_since is None else now - self._closed_since
        if closed:
            status = "DROWSY" if closed_duration >= self.closed_seconds else "TIRED"
        else:
            status = "AWAKE"

        frequency = len(self._blink_times) * 60.0 / self.history_seconds
        closure_score = min(100.0, closed_duration / max(self.closed_seconds, 0.01) * 100.0)
        ear_score = min(100.0, max(0.0, (self.threshold - ear) / max(self.threshold, 0.01) * 100.0))
        score = max(closure_score, ear_score * 0.65)
        if status == "AWAKE":
            score *= 0.35

        self.state = DrowsinessState(
            status=status,
            eye_status="CLOSED" if closed else "OPEN",
            ear=ear,
            blink_count=self.state.blink_count,
            blink_frequency=frequency,
            closed_duration=closed_duration,
            score=min(100.0, score),
            alarm_required=status == "DROWSY",
        )
        return self.state
