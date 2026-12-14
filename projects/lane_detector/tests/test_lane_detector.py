import numpy as np
import pytest

from projects.lane_detector.core import VARIANTS, LaneTracker, run
from projects.lane_detector.samples.make_sample import synthetic_road


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_finds_both_lanes_on_a_straight_day_road(variant):
    result = run([synthetic_road()], {"variant": variant})
    assert result.metrics["lanes_found"] == 2
    # the synthetic car drives exactly in the middle of its lane
    assert abs(result.metrics["offset_from_centre_m"]) < 0.25
    assert result.metrics["departure_warning"] is False


def test_hough_baseline_returns_overlay_and_edges():
    result = run([synthetic_road()], {"variant": "hough"})
    labels = [label for label, _ in result.images]
    assert labels == ["Detected lanes", "Canny edges in ROI"]
    assert result.images[0][1].shape == (540, 960, 3)


def test_curved_variant_measures_the_bend():
    # make_sample bends the road with x = c * y^2; for curve=0.25 the true radius is ~146 m
    result = run([synthetic_road(curve=0.25)], {"variant": "curved"})
    assert result.metrics["lanes_found"] == 2
    assert result.metrics["turn"] == "right"
    assert 120 < result.metrics["curve_radius_m"] < 175


def test_curved_variant_calls_a_straight_road_straight():
    result = run([synthetic_road()], {"variant": "curved"})
    assert result.metrics["turn"] == "straight"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_night_variant_beats_baseline_in_the_dark(seed):
    frame = synthetic_road(night=True, seed=seed)
    assert run([frame], {"variant": "night"}).metrics["lanes_found"] == 2
    # fixed Canny thresholds see almost no edges in a dark, low-contrast frame
    assert run([frame], {"variant": "hough"}).metrics["lanes_found"] < 2


def test_departure_warning_when_car_drifts():
    frame = synthetic_road()
    shifted = np.roll(frame, -80, axis=1)  # camera moved right => car drifted towards the right line
    metrics = run([shifted], {"variant": "hough"}).metrics
    assert metrics["offset_from_centre_m"] > 0.5 and metrics["departure_warning"] is True


def test_tracker_keeps_last_fit_when_a_side_drops_out():
    tracker = LaneTracker(alpha=0.5, max_missing=2)
    fit = np.array([1.0, 2.0])
    tracker.update({"left": fit, "right": fit})
    smoothed = tracker.update({"left": None, "right": fit * 3})
    assert np.allclose(smoothed["left"], fit)  # reused
    assert np.allclose(smoothed["right"], fit * 2)  # 0.5 * 3x + 0.5 * x


def test_unknown_variant_rejected():
    with pytest.raises(ValueError):
        run([synthetic_road()], {"variant": "nope"})
