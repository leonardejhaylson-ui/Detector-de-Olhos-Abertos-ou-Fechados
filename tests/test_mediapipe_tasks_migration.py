from pathlib import Path


LEGACY_MEDIAPIPE_API = "mp" + ".solutions"


def test_face_detector_uses_tasks_vision_api():
    source = Path("app/vision/face_detector.py").read_text(encoding="utf-8")

    assert "from mediapipe.tasks import python" in source
    assert "from mediapipe.tasks.python import vision" in source
    assert "FaceLandmarker.create_from_options" in source
    assert LEGACY_MEDIAPIPE_API not in source


def test_project_does_not_contain_legacy_mediapipe_api():
    python_files = Path(".").glob("**/*.py")

    matches = [
        str(path)
        for path in python_files
        if ".venv" not in path.parts and LEGACY_MEDIAPIPE_API in path.read_text(encoding="utf-8")
    ]

    assert matches == []


def test_requirements_pin_requested_mediapipe_version():
    requirements = Path("requirements.txt").read_text(encoding="utf-8")

    assert "mediapipe==0.10.35" in requirements
