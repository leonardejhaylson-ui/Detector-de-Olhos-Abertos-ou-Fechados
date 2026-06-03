import pytest

from app.vision.eye_detector import EyeDetector, EyeState


def test_calculate_ear_for_open_eye():
    points = [(0, 0), (2, -3), (8, -3), (10, 0), (8, 3), (2, 3)]

    assert EyeDetector.calculate_ear(points) == pytest.approx(0.6)


def test_calculate_ear_requires_six_points():
    with pytest.raises(ValueError):
        EyeDetector.calculate_ear([(0, 0)] * 5)


def test_analyze_classifies_average_eye_state():
    face_points = [(0, 0)] * 468
    open_eye = [(0, 0), (2, -3), (8, -3), (10, 0), (8, 3), (2, 3)]
    closed_eye = [(0, 0), (2, 0), (8, 0), (10, 0), (8, 0), (2, 0)]

    for index, point in zip(EyeDetector.LEFT_EYE_INDICES, open_eye):
        face_points[index] = point
    for index, point in zip(EyeDetector.RIGHT_EYE_INDICES, closed_eye):
        face_points[index] = point

    analysis = EyeDetector(ear_threshold=0.23).analyze(face_points)

    assert analysis.left.state == EyeState.OPEN
    assert analysis.right.state == EyeState.CLOSED
    assert analysis.state == EyeState.OPEN
