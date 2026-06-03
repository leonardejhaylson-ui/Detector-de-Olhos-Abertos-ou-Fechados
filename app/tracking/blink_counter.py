"""Blink event tracking with duplicate-count protection."""

from __future__ import annotations

from dataclasses import dataclass

from app.vision.eye_detector import EyeState


@dataclass(slots=True)
class BlinkCounter:
    """Count one blink per complete closed-to-open eye transition."""

    consecutive_closed_frames_required: int = 2
    total_blinks: int = 0
    _closed_frames: int = 0
    _blink_armed: bool = False

    def update(self, state: EyeState) -> int:
        """Update the counter from the current state and return total blinks."""

        if state == EyeState.CLOSED:
            self._closed_frames += 1
            if self._closed_frames >= self.consecutive_closed_frames_required:
                self._blink_armed = True
            return self.total_blinks

        if self._blink_armed:
            self.total_blinks += 1

        self._closed_frames = 0
        self._blink_armed = False
        return self.total_blinks

    def reset(self) -> None:
        """Reset all blink-tracking state."""

        self.total_blinks = 0
        self._closed_frames = 0
        self._blink_armed = False
