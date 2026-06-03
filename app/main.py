"""Entry point for the real-time eye monitoring application."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import cv2

from app.config.settings import AppSettings, settings
from app.logs.logger import EventLogger
from app.tracking.blink_counter import BlinkCounter
from app.ui.overlay import OverlayRenderer
from app.utils.helpers import FPSCounter, now_seconds
from app.vision.drowsiness_detector import DrowsinessDetector
from app.vision.eye_detector import EyeDetector, EyeState
from app.vision.face_detector import FaceDetector


def parse_args() -> argparse.Namespace:
    """Parse CLI options that tune camera and detection sensitivity."""

    parser = argparse.ArgumentParser(description="Sistema inteligente de monitoramento de olhos.")
    parser.add_argument("--camera", type=int, default=settings.camera_index, help="Índice da webcam.")
    parser.add_argument("--ear-threshold", type=float, default=settings.ear_threshold, help="Sensibilidade EAR.")
    parser.add_argument(
        "--drowsiness-seconds",
        type=float,
        default=settings.drowsiness_seconds,
        help="Tempo com olhos fechados para alerta.",
    )
    parser.add_argument("--width", type=int, default=settings.frame_width, help="Largura do frame.")
    parser.add_argument("--height", type=int, default=settings.frame_height, help="Altura do frame.")
    parser.add_argument(
        "--model",
        default=str(settings.face_landmarker_model_path),
        help="Caminho do modelo .task do MediaPipe Face Landmarker.",
    )
    return parser.parse_args()


def build_settings(args: argparse.Namespace) -> AppSettings:
    """Build runtime settings from defaults plus CLI overrides."""

    return replace(
        settings,
        camera_index=args.camera,
        ear_threshold=args.ear_threshold,
        drowsiness_seconds=args.drowsiness_seconds,
        frame_width=args.width,
        frame_height=args.height,
        face_landmarker_model_path=Path(args.model),
    )


class EyeMonitorApp:
    """Coordinate camera capture, detection, tracking, overlay and logging."""

    def __init__(self, app_settings: AppSettings) -> None:
        self.settings = app_settings
        self.logger = EventLogger(app_settings.log_dir)
        self.face_detector = FaceDetector(
            max_num_faces=app_settings.max_num_faces,
            min_detection_confidence=app_settings.min_detection_confidence,
            min_tracking_confidence=app_settings.min_tracking_confidence,
            model_asset_path=app_settings.face_landmarker_model_path,
        )
        self.eye_detector = EyeDetector(app_settings.ear_threshold)
        self.blink_counter = BlinkCounter(app_settings.consecutive_closed_frames)
        self.drowsiness_detector = DrowsinessDetector(app_settings.drowsiness_seconds)
        self.overlay = OverlayRenderer()
        self.fps_counter = FPSCounter()
        self._last_logged_state: EyeState | None = None
        self._drowsiness_logged = False

    def run(self) -> None:
        """Start the webcam loop. Press 'q' or ESC to stop."""

        capture = cv2.VideoCapture(self.settings.camera_index)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.frame_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.frame_height)
        start_time = now_seconds()

        if not capture.isOpened():
            raise RuntimeError(f"Não foi possível abrir a câmera {self.settings.camera_index}")

        try:
            while True:
                success, frame = capture.read()
                if not success:
                    raise RuntimeError("Falha ao capturar frame da webcam")

                fps = self.fps_counter.update()
                elapsed = now_seconds() - start_time
                detections = self.face_detector.detect(frame)

                if detections:
                    detection = detections[0]
                    print("Rosto detectado")
                    self.overlay.draw_face(frame, detection)
                    analysis = self.eye_detector.analyze(detection.points)
                    print("Olho esquerdo detectado")
                    print("Olho direito detectado")
                    blink_count = self.blink_counter.update(analysis.state)
                    drowsy = self.drowsiness_detector.update(analysis.state)
                    self._log_state_transitions(analysis.state, drowsy)
                    self.overlay.draw_eyes(frame, analysis)
                    self.overlay.draw_status_panel(
                        frame,
                        analysis.state,
                        fps,
                        elapsed,
                        blink_count,
                        analysis.average_ear,
                        drowsy,
                    )
                else:
                    self.overlay.draw_no_face(frame)

                cv2.imshow("Eye Monitor", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
        except Exception as exc:
            self.logger.error("Erro durante execução", exc)
            raise
        finally:
            capture.release()
            cv2.destroyAllWindows()
            self.face_detector.close()

    def _log_state_transitions(self, state: EyeState, drowsy: bool) -> None:
        if state != self._last_logged_state:
            if state == EyeState.CLOSED:
                self.logger.status("OLHOS FECHADOS")
            else:
                self.logger.status("OLHOS ABERTOS")
            self._last_logged_state = state

        if drowsy and not self._drowsiness_logged:
            self.logger.alert("SONOLÊNCIA DETECTADA")
            self._drowsiness_logged = True
        elif not drowsy:
            self._drowsiness_logged = False


def main() -> None:
    """CLI entry point."""

    app = EyeMonitorApp(build_settings(parse_args()))
    app.run()


if __name__ == "__main__":
    main()
