"""Continuous eye-closure monitoring for drowsiness alerts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from app.utils.helpers import now_seconds
from app.vision.eye_detector import EyeState


@dataclass(slots=True)
class DrowsinessDetector:
    """Detect when eyes stay closed longer than a configured threshold."""

    threshold_seconds: float = 3.0
    clock: Callable[[], float] = now_seconds
    closed_since: float | None = None
    alert_active: bool = False

    def update(self, state: EyeState) -> bool:
        """Return True while drowsiness alert conditions are active."""

        current_time = self.clock()
        if state == EyeState.CLOSED:
            if self.closed_since is None:
                self.closed_since = current_time
                self.alert_active = False
                return False

            self.alert_active = (current_time - self.closed_since) >= self.threshold_seconds
            return self.alert_active

        self.closed_since = None
        self.alert_active = False
        return False

    def closed_duration(self) -> float:
        """Return current continuous closed-eye duration in seconds."""

        if self.closed_since is None:
            return 0.0
        return max(0.0, self.clock() - self.closed_since)
