"""Application settings for the eye monitoring system."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class AppSettings:
    """Runtime configuration with safe defaults for real-time monitoring."""

    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    ear_threshold: float = 0.23
    consecutive_closed_frames: int = 2
    drowsiness_seconds: float = 3.0
    max_num_faces: int = 1
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    log_dir: Path = Path("logs")
    system_log_file: Path = Path("logs/system.log")
    error_log_file: Path = Path("logs/errors.log")
    alert_sound_enabled: bool = False
    face_landmarker_model_path: Path = Path("models/face_landmarker.task")


settings = AppSettings()
