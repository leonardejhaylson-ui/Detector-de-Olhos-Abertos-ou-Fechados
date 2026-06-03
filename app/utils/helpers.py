"""General helper functions used by the monitoring pipeline."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Iterable, Tuple

Point = Tuple[int, int]


def euclidean_distance(point_a: Point, point_b: Point) -> float:
    """Return the Euclidean distance between two 2D points."""

    return math.dist(point_a, point_b)


def now_seconds() -> float:
    """Return a monotonic timestamp suitable for elapsed-time measurements."""

    return time.monotonic()


@dataclass(slots=True)
class FPSCounter:
    """Small moving-average FPS counter for smooth overlay values."""

    window_size: int = 20
    _timestamps: Deque[float] = field(default_factory=deque)

    def update(self, timestamp: float | None = None) -> float:
        """Register a rendered frame and return the current moving-average FPS."""

        current = now_seconds() if timestamp is None else timestamp
        self._timestamps.append(current)
        while len(self._timestamps) > self.window_size:
            self._timestamps.popleft()

        if len(self._timestamps) < 2:
            return 0.0

        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed


def average(values: Iterable[float]) -> float:
    """Return the arithmetic mean for an iterable, or 0.0 when empty."""

    values_list = list(values)
    if not values_list:
        return 0.0
    return sum(values_list) / len(values_list)
