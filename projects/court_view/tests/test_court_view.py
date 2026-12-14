import numpy as np
import pytest

from projects.court_view.core import DEFAULT_PARAMS, VARIANTS, analyse, run
from projects.court_view.court_model import LENGTH, WIDTH, model_points
from projects.court_view.samples.make_sample import TRUE_CORNERS, synthetic_court


def _corner_error(img, variant):
    found = analyse(img, {**DEFAULT_PARAMS, "variant": variant})
    return float(np.abs(found["corners"] - TRUE_CORNERS).max())


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_corners_found_with_plain_stands(variant, seed):
    img, _ = synthetic_court(seed=seed)
    assert _corner_error(img, variant) < 6  # px, on a 1280x800 photo


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_colour_mask_survives_busy_stands_where_baseline_fails(seed):
    img, _ = synthetic_court(seed=seed, busy_stands=True)
    assert _corner_error(img, "colour") < 6
    # white railings and stair aisles out-vote the court lines in the baseline's Hough step
    assert _corner_error(img, "template") > 50


def test_top_down_view_has_metric_size():
    result = run([synthetic_court()[0]])
    top = dict(result.images)["Top-down view"]
    assert top.shape[:2] == ((WIDTH + 4) * 20, (LENGTH + 4) * 20)  # 20 px per metre + 2 m margin
    assert result.metrics["line_alignment_px"] < 2


def test_heatmap_projects_players_to_court_metres():
    img, players = synthetic_court(seed=2)
    metrics = run([img], {"variant": "heatmap"}).metrics
    pos = [tuple(map(float, p.strip("()").split(","))) for p in metrics["positions_m"].split("; ")]
    errors = [min(np.hypot(x - a, y - b) for a, b in pos) for x, y, _ in players]
    assert sum(e < 0.4 for e in errors) >= 9  # 9 of 10 players within 40 cm


def test_heatmap_accumulates_frames():
    frames = [synthetic_court(seed=s)[0] for s in (10, 11, 12)]
    one = run(frames[:1], {"variant": "heatmap"}).metrics["player_positions"]
    three = run(frames, {"variant": "heatmap"}).metrics["player_positions"]
    assert three > 2 * one


def test_model_has_all_markings():
    pts = model_points(0.5)
    assert pts[:, 0].min() == 0 and pts[:, 0].max() == LENGTH
    assert pts[:, 1].min() == 0 and pts[:, 1].max() == WIDTH


def test_no_court_gives_clear_error():
    img = np.random.default_rng(0).integers(0, 255, (400, 600, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="court"):
        run([img])
