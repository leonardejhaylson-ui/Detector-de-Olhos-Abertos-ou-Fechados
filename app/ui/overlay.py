"""OpenCV drawing helpers for the real-time monitoring interface."""

from __future__ import annotations

import cv2
import numpy as np

from app.vision.eye_detector import EyeState, EyesAnalysis
from app.vision.face_detector import FaceDetectionResult

GREEN = (0, 200, 0)
RED = (0, 0, 255)
YELLOW = (0, 220, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE = (255, 120, 0)


class OverlayRenderer:
    """Render face, eye, status, FPS, blink and drowsiness information."""

    def draw_face(self, frame: np.ndarray, detection: FaceDetectionResult) -> None:
        """Draw a bounding box and face-detected label."""

        x_min, y_min, x_max, y_max = detection.bounding_box
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), GREEN, 2)
        self._put_text(frame, "Rosto detectado", (x_min, max(y_min - 10, 25)), GREEN)

    def draw_eyes(self, frame: np.ndarray, analysis: EyesAnalysis) -> None:
        """Draw the landmarks used in eye analysis and their labels."""

        for eye in (analysis.left, analysis.right):
            color = GREEN if eye.state == EyeState.OPEN else RED
            for point in eye.points:
                cv2.circle(frame, point, 2, color, -1)
            if eye.points:
                label_position = (eye.points[0][0] - 35, eye.points[0][1] - 12)
                self._put_text(frame, f"{eye.name} detectado", label_position, color, scale=0.45)

    def draw_status_panel(
        self,
        frame: np.ndarray,
        state: EyeState,
        fps: float,
        elapsed_seconds: float,
        blink_count: int,
        ear: float,
        drowsiness_alert: bool,
    ) -> None:
        """Draw the main monitoring information on top of the video frame."""

        status_color = GREEN if state == EyeState.OPEN else RED
        rows = [
            (f"STATUS: {state.value}", status_color),
            (f"FPS: {fps:.1f}", WHITE),
            (f"Tempo: {elapsed_seconds:.1f}s", WHITE),
            (f"Piscadas: {blink_count}", WHITE),
            (f"EAR: {ear:.3f}", WHITE),
        ]

        panel_width = 310
        panel_height = 35 + len(rows) * 28
        cv2.rectangle(frame, (10, 10), (panel_width, panel_height), BLACK, -1)
        cv2.rectangle(frame, (10, 10), (panel_width, panel_height), BLUE, 1)

        y = 40
        for text, color in rows:
            self._put_text(frame, text, (20, y), color)
            y += 28

        if drowsiness_alert:
            self.draw_drowsiness_alert(frame)

    def draw_no_face(self, frame: np.ndarray) -> None:
        """Show a friendly message when no face is detected."""

        self._put_text(frame, "Nenhum rosto detectado", (20, 40), YELLOW)

    def draw_drowsiness_alert(self, frame: np.ndarray) -> None:
        """Render a high-contrast drowsiness warning."""

        height, width = frame.shape[:2]
        text = "ALERTA DE SONOLENCIA"
        cv2.rectangle(frame, (0, height - 90), (width, height), RED, -1)
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
        x = max(10, (width - text_size[0]) // 2)
        self._put_text(frame, text, (x, height - 35), WHITE, scale=1.2, thickness=3)

    @staticmethod
    def _put_text(
        frame: np.ndarray,
        text: str,
        origin: tuple[int, int],
        color: tuple[int, int, int],
        scale: float = 0.65,
        thickness: int = 2,
    ) -> None:
        cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
