"""Logging configuration for system and error events."""

from __future__ import annotations

import logging
from pathlib import Path

from app.config.settings import settings

SYSTEM_LOGGER_NAME = "eye_monitor.system"
ERROR_LOGGER_NAME = "eye_monitor.errors"


class EventLogger:
    """Thin wrapper around Python logging with project-specific event helpers."""

    def __init__(self, log_dir: Path | None = None) -> None:
        self.log_dir = log_dir or settings.log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.system_logger = self._configure_logger(
            SYSTEM_LOGGER_NAME,
            settings.system_log_file,
            level=logging.INFO,
        )
        self.error_logger = self._configure_logger(
            ERROR_LOGGER_NAME,
            settings.error_log_file,
            level=logging.ERROR,
        )

    @staticmethod
    def _configure_logger(name: str, file_path: Path, level: int) -> logging.Logger:
        logger = logging.getLogger(name)
        logger.setLevel(level)
        logger.propagate = False

        resolved_path = Path(file_path)
        resolved_path.parent.mkdir(parents=True, exist_ok=True)

        if not any(
            isinstance(handler, logging.FileHandler)
            and Path(handler.baseFilename) == resolved_path.resolve()
            for handler in logger.handlers
        ):
            handler = logging.FileHandler(resolved_path, encoding="utf-8")
            handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
            logger.addHandler(handler)

        return logger

    def status(self, message: str) -> None:
        """Record a status transition such as opened or closed eyes."""

        self.system_logger.info("STATUS -> %s", message)

    def alert(self, message: str) -> None:
        """Record a relevant alert such as detected drowsiness."""

        self.system_logger.info("ALERTA -> %s", message)

    def error(self, message: str, exc: BaseException | None = None) -> None:
        """Record application exceptions in the dedicated error log."""

        if exc is None:
            self.error_logger.error(message)
        else:
            self.error_logger.exception("%s: %s", message, exc)
