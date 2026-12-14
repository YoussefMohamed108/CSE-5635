import numpy as np
import pytest

from projects.coin_counter.core import (COINS, VARIANTS, classify_by_size, classify_with_colour,
                                        find_reference_card, metal_of, run)
from projects.coin_counter.samples.make_sample import CARD_MM, PX_PER_MM, synthetic_coins


def _truth(names):
    return round(sum(COINS[n][1] for n in names), 2)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scattered_coins_total_is_exact(variant, seed):
    img, names = synthetic_coins(seed=seed)
    metrics = run([img], {"variant": variant}).metrics
    assert metrics["total_egp"] == pytest.approx(_truth(names))
    assert metrics["calibration"].startswith("reference card")


def test_reference_card_gives_the_scale():
    img, _ = synthetic_coins()
    corners = find_reference_card(img)
    assert corners is not None
    side = np.mean([np.linalg.norm(corners[i] - corners[(i + 1) % 4]) for i in range(4)])
    assert side / CARD_MM == pytest.approx(PX_PER_MM, rel=0.02)


def test_watershed_separates_touching_coins():
    ok = 0
    for seed in range(5):
        img, names = synthetic_coins(touching=True, seed=seed)
        metrics = run([img], {"variant": "watershed"}).metrics
        ok += metrics["coins"] == len(names) and metrics["total_egp"] == pytest.approx(_truth(names))
    assert ok >= 4  # baseline HoughCircles gets ~3/5 on the same photos


def test_colour_survives_a_wrong_scale():
    # e.g. the card is not flat or the phone is tilted: scale is ~3% off
    wins = 0
    for seed in range(4):
        img, names = synthetic_coins(seed=seed)
        colour = run([img], {"variant": "colour", "card_mm": 48.5}).metrics["total_egp"]
        size_only = run([img], {"variant": "hough", "card_mm": 48.5}).metrics["total_egp"]
        assert colour == pytest.approx(_truth(names))
        wins += size_only != pytest.approx(_truth(names))
    assert wins >= 3


def test_metal_classification_white_balances_against_paper():
    warm_paper = np.array([170.0, 215.0, 240.0])  # yellow lamp: paper looks cream
    warm_silver = np.array([140.0, 175.0, 195.0])  # silver looks cream too
    assert metal_of(warm_silver, warm_paper) == "silver"
    assert metal_of(np.array([70.0, 170.0, 215.0]), np.array([225.0, 225.0, 225.0])) == "gold"
    assert metal_of(np.array([70.0, 115.0, 190.0]), np.array([225.0, 225.0, 225.0])) == "copper"


def test_size_and_colour_classifiers():
    assert classify_by_size(19.2, 1.2) == "10 pt"
    assert classify_by_size(30.0, 1.2) == "unknown"
    # 18.6 mm is ambiguous by size (5 pt vs 10 pt) but a silver coin cannot be a 5 pt
    assert classify_with_colour(18.4, ("silver", "silver"), 1.2) == "10 pt"
    assert classify_with_colour(24.0, ("gold", "gold"), 1.2) == "50 pt"


def test_without_card_falls_back_to_largest_coin():
    img, names = synthetic_coins(card=False)
    metrics = run([img]).metrics
    assert "no card" in metrics["calibration"]
    assert metrics["total_egp"] == pytest.approx(_truth(names))  # sample contains 1 EGP coins
