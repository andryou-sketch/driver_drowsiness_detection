"""Non-blocking, fail-safe audible alarm."""

from __future__ import annotations

import platform
import threading
import time
from pathlib import Path


class Alarm:
    def __init__(self, sound_file: Path, enabled: bool = True, repeat_seconds: float = 1.0) -> None:
        self.sound_file = Path(sound_file)
        self.enabled = enabled
        self.repeat_seconds = repeat_seconds
        self._active = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        if not enabled:
            self.stop()

    def start(self) -> None:
        if not self.enabled or self._active:
            return
        self._active = True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._active = False
        self._stop_event.set()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._play_once()
            self._stop_event.wait(self.repeat_seconds)

    def _play_once(self) -> None:
        try:
            if platform.system() == "Windows":
                import winsound
                if self.sound_file.exists():
                    winsound.PlaySound(str(self.sound_file), winsound.SND_FILENAME | winsound.SND_SYNC)
                else:
                    winsound.Beep(1200, 450)
                return
            try:
                import pygame # type: ignore
                if self.sound_file.exists():
                    if not pygame.mixer.get_init():
                        pygame.mixer.init()
                    pygame.mixer.music.load(str(self.sound_file))
                    pygame.mixer.music.play()
                    time.sleep(0.45)
                    pygame.mixer.music.stop()
                    return
            except Exception:
                pass
            print("\aDROWSINESS ALERT", flush=True)
        except Exception:
            # Audio failure must never terminate the camera application.
            print("DROWSINESS ALERT (audio unavailable)", flush=True)
