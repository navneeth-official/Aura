"""Lightweight UI state events and cancellation token shared by Aura's backend and desktop HUD."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Literal

AuraStatus = Literal["sleeping", "listening", "thinking", "working", "done", "error", "stopped"]

MOUSE_SPEED_DURATIONS: dict[str, float] = {
    "deliberate": 0.55,
    "balanced": 0.25,
    "fast": 0.10,
}


def duration_for_mouse_speed(speed: str, fallback: float = 0.25) -> float:
    """Map Skydive-style speed label ('deliberate', 'balanced', 'fast') to mouse move seconds."""
    return MOUSE_SPEED_DURATIONS.get((speed or "").strip().lower(), fallback)


def speed_label_for_duration(seconds: float) -> str:
    """Return the closest named speed preset for a given move duration."""
    if seconds >= 0.42:
        return "deliberate"
    if seconds <= 0.16:
        return "fast"
    return "balanced"


@dataclass(frozen=True)
class TrackProgressItem:
    """Compact status row for one task inside the HUD's collapsible drawer."""

    track_id: str
    name: str
    status: Literal["pending", "active", "done", "failed"] = "pending"


@dataclass(frozen=True)
class AuraUIEvent:
    """Immutable snapshot pushed from Aura's session/agent threads to the desktop HUD."""

    status: AuraStatus
    headline: str = ""
    detail: str = ""
    transcript: str | None = None
    tracks: list[TrackProgressItem] = field(default_factory=list)
    log_line: str | None = None
    audio_level: float | None = None


EventCallback = Callable[[AuraUIEvent], None]


class DoubleEscapeDetector:
    """Triggers stop only when Escape is pressed twice within a short window (default 1.0s)."""

    def __init__(self, window_seconds: float = 1.0) -> None:
        self.window_seconds = window_seconds
        self._last_press: float | None = None

    def register_press(self, now: float | None = None) -> bool:
        """Record an Escape press; return True if this completes a double-press stop gesture."""
        ts = time.monotonic() if now is None else now
        if self._last_press is not None and (ts - self._last_press) <= self.window_seconds:
            self._last_press = None
            return True
        self._last_press = ts
        return False


class SafeCancelFlag:
    """Thin wrapper around threading.Event for safe cross-thread stop requests."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def request_stop(self) -> None:
        self._event.set()

    def clear(self) -> None:
        self._event.clear()

    def is_set(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout=timeout)
