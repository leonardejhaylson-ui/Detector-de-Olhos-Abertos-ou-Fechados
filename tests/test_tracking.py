import pytest

from app.tracking.blink_counter import BlinkCounter
from app.vision.drowsiness_detector import DrowsinessDetector
from app.vision.eye_detector import EyeState


def test_blink_counter_counts_only_closed_to_open_transition():
    counter = BlinkCounter(consecutive_closed_frames_required=2)

    sequence = [
        EyeState.OPEN,
        EyeState.CLOSED,
        EyeState.CLOSED,
        EyeState.CLOSED,
        EyeState.OPEN,
        EyeState.OPEN,
    ]

    totals = [counter.update(state) for state in sequence]

    assert totals[-1] == 1


def test_blink_counter_ignores_short_closure():
    counter = BlinkCounter(consecutive_closed_frames_required=2)

    counter.update(EyeState.CLOSED)
    total = counter.update(EyeState.OPEN)

    assert total == 0


def test_drowsiness_detector_alerts_after_threshold():
    current_time = 10.0

    def clock():
        return current_time

    detector = DrowsinessDetector(threshold_seconds=3.0, clock=clock)

    assert detector.update(EyeState.CLOSED) is False
    current_time = 12.9
    assert detector.update(EyeState.CLOSED) is False
    current_time = 13.1
    assert detector.update(EyeState.CLOSED) is True
    assert detector.closed_duration() == pytest.approx(3.1)
    assert detector.update(EyeState.OPEN) is False
