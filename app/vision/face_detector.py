"""Face detection based on MediaPipe Face Mesh landmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List, Tuple

import cv2
import mediapipe as mp
import numpy as np

Point = Tuple[int, int]


@dataclass(slots=True)
class FaceDetectionResult:
    """Normalized result for one detected face."""

    landmarks: Any
    points: List[Point]
    bounding_box: Tuple[int, int, int, int]


class FaceDetector:
    """Detect faces and facial landmarks with MediaPipe Face Mesh."""

    def __init__(
        self,
        max_num_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=max_num_faces,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, frame: np.ndarray) -> list[FaceDetectionResult]:
        """Return Face Mesh landmarks and pixel-space bounding boxes for a frame."""

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self._face_mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            return []

        height, width = frame.shape[:2]
        detections: list[FaceDetectionResult] = []
        for face_landmarks in results.multi_face_landmarks:
            points = self._landmarks_to_points(face_landmarks.landmark, width, height)
            detections.append(
                FaceDetectionResult(
                    landmarks=face_landmarks,
                    points=points,
                    bounding_box=self._bounding_box(points, width, height),
                )
            )
        return detections

    @staticmethod
    def _landmarks_to_points(landmarks: Iterable[Any], width: int, height: int) -> list[Point]:
        return [
            (
                min(max(int(landmark.x * width), 0), width - 1),
                min(max(int(landmark.y * height), 0), height - 1),
            )
            for landmark in landmarks
        ]

    @staticmethod
    def _bounding_box(points: list[Point], width: int, height: int) -> Tuple[int, int, int, int]:
        x_values = [point[0] for point in points]
        y_values = [point[1] for point in points]
        x_min = max(min(x_values), 0)
        y_min = max(min(y_values), 0)
        x_max = min(max(x_values), width - 1)
        y_max = min(max(y_values), height - 1)
        return x_min, y_min, x_max, y_max

    def close(self) -> None:
        """Release MediaPipe resources."""

        self._face_mesh.close()
