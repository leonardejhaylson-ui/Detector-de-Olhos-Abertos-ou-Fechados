"""Eye landmark extraction and Eye Aspect Ratio classification."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Dict, List, Sequence, Tuple

from app.utils.helpers import average, euclidean_distance

Point = Tuple[int, int]


class EyeState(StrEnum):
    """Supported eye classifications."""

    OPEN = "ABERTO"
    CLOSED = "FECHADO"


@dataclass(frozen=True, slots=True)
class EyeAnalysis:
    """Computed state and metrics for one eye."""

    name: str
    points: List[Point]
    ear: float
    state: EyeState


@dataclass(frozen=True, slots=True)
class EyesAnalysis:
    """Combined analysis for both eyes."""

    left: EyeAnalysis
    right: EyeAnalysis
    average_ear: float
    state: EyeState


class EyeDetector:
    """Locate both eyes in Face Mesh landmarks and classify their openness."""

    LEFT_EYE_INDICES = (33, 160, 158, 133, 153, 144)
    RIGHT_EYE_INDICES = (362, 385, 387, 263, 373, 380)

    def __init__(self, ear_threshold: float = 0.23) -> None:
        self.ear_threshold = ear_threshold

    def analyze(self, face_points: Sequence[Point]) -> EyesAnalysis:
        """Analyze left/right eyes and return the aggregated open/closed state."""

        left = self._analyze_eye("Olho esquerdo", face_points, self.LEFT_EYE_INDICES)
        right = self._analyze_eye("Olho direito", face_points, self.RIGHT_EYE_INDICES)
        average_ear = average((left.ear, right.ear))
        state = EyeState.CLOSED if average_ear < self.ear_threshold else EyeState.OPEN
        return EyesAnalysis(left=left, right=right, average_ear=average_ear, state=state)

    def points_by_eye(self, face_points: Sequence[Point]) -> Dict[str, List[Point]]:
        """Return pixel-space points used to analyze each eye."""

        return {
            "left": [face_points[index] for index in self.LEFT_EYE_INDICES],
            "right": [face_points[index] for index in self.RIGHT_EYE_INDICES],
        }

    def _analyze_eye(self, name: str, face_points: Sequence[Point], indices: Sequence[int]) -> EyeAnalysis:
        points = [face_points[index] for index in indices]
        ear = self.calculate_ear(points)
        state = EyeState.CLOSED if ear < self.ear_threshold else EyeState.OPEN
        return EyeAnalysis(name=name, points=points, ear=ear, state=state)

    @staticmethod
    def calculate_ear(eye_points: Sequence[Point]) -> float:
        """Calculate Eye Aspect Ratio using six eye landmarks.

        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
        """

        if len(eye_points) != 6:
            raise ValueError("EAR requires exactly six eye points")

        horizontal = euclidean_distance(eye_points[0], eye_points[3])
        if horizontal == 0:
            return 0.0

        vertical_1 = euclidean_distance(eye_points[1], eye_points[5])
        vertical_2 = euclidean_distance(eye_points[2], eye_points[4])
        return (vertical_1 + vertical_2) / (2.0 * horizontal)
