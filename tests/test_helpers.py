import pytest

from app.utils.helpers import FPSCounter, average, euclidean_distance


def test_euclidean_distance():
    assert euclidean_distance((0, 0), (3, 4)) == 5


def test_average_empty_returns_zero():
    assert average([]) == 0.0


def test_fps_counter_moving_average():
    counter = FPSCounter(window_size=3)

    assert counter.update(0.0) == 0.0
    assert counter.update(0.5) == pytest.approx(2.0)
    assert counter.update(1.0) == pytest.approx(2.0)
