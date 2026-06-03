"""Face detection based on the MediaPipe Tasks Vision Face Landmarker API."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any, Iterable, List, Tuple
from urllib.error import URLError
from urllib.request import urlretrieve

import cv2
from mediapipe import Image, ImageFormat
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

Point = Tuple[int, int]
DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
DEFAULT_MODEL_PATH = Path("models/face_landmarker.task")


@dataclass(slots=True)
class FaceDetectionResult:
    """Normalized result for one detected face."""

    landmarks: Any
    points: List[Point]
    bounding_box: Tuple[int, int, int, int]


class FaceDetector:
    """Detect faces and facial landmarks with MediaPipe Tasks Vision.

    The public interface intentionally mirrors the previous Face Mesh wrapper so
    the rest of the project can keep calling ``detect(frame)`` and ``close()``.
    """

    def __init__(
        self,
        max_num_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_asset_path: str | Path = DEFAULT_MODEL_PATH,
    ) -> None:
        self.model_asset_path = self._ensure_model_asset(Path(model_asset_path))
        self._last_timestamp_ms = 0
        base_options = python.BaseOptions(model_asset_path=str(self.model_asset_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._face_landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame: np.ndarray) -> list[FaceDetectionResult]:
        """Return facial landmarks and pixel-space bounding boxes for a frame."""

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)
        results = self._face_landmarker.detect_for_video(mp_image, self._next_timestamp_ms())

        if not results.face_landmarks:
            return []

        height, width = frame.shape[:2]
        detections: list[FaceDetectionResult] = []
        for face_landmarks in results.face_landmarks:
            points = self._landmarks_to_points(face_landmarks, width, height)
            detections.append(
                FaceDetectionResult(
                    landmarks=face_landmarks,
                    points=points,
                    bounding_box=self._bounding_box(points, width, height),
                )
            )
        return detections

    def _next_timestamp_ms(self) -> int:
        """Return a monotonically increasing timestamp required by VIDEO mode."""

        timestamp_ms = int(monotonic() * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms
        return timestamp_ms

    @staticmethod
    def _ensure_model_asset(model_asset_path: Path) -> Path:
        """Ensure the Face Landmarker task model exists locally."""

        if model_asset_path.exists():
            return model_asset_path

        model_asset_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            urlretrieve(DEFAULT_MODEL_URL, model_asset_path)
        except (OSError, URLError) as exc:
            raise RuntimeError(
                "Modelo do MediaPipe Face Landmarker não encontrado. "
                f"Baixe {DEFAULT_MODEL_URL} e salve em {model_asset_path}."
            ) from exc
        return model_asset_path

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

        self._face_landmarker.close()
