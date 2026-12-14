import numpy as np
import pytest

from projects.produce_sizer.core import DEFAULT_PARAMS, VARIANTS, find_card, run
from projects.produce_sizer.samples.make_sample import CORNERS_PHOTO, synthetic_produce

TRUE_LENGTH, TRUE_WIDTH = 72.0, 64.0  # the synthetic orange, in mm


def test_card_is_found_not_the_table():
    corners = find_card(synthetic_produce(), DEFAULT_PARAMS)
    # the card is small: far from the table corners, and its area is a few % of the photo
    assert np.abs(corners - CORNERS_PHOTO).max() > 50


@pytest.mark.parametrize("variant", VARIANTS)
def test_size_within_2mm_on_a_plain_table(variant):
    m = run([synthetic_produce(12)], {"variant": variant}).metrics
    assert abs(m["length_mm"] - TRUE_LENGTH) < 2.0
    assert abs(m["width_mm"] - TRUE_WIDTH) < 2.0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_grabcut_beats_otsu_on_a_cluttered_placemat(seed):
    img = synthetic_produce(50, clutter=True, seed=seed)
    otsu = run([img], {"variant": "otsu"}).metrics
    grab = run([img], {"variant": "grabcut"}).metrics
    assert abs(grab["length_mm"] - TRUE_LENGTH) < 2.5
    assert abs(otsu["length_mm"] - TRUE_LENGTH) > 10  # the global threshold merges placemat blobs


@pytest.mark.parametrize("hue,grade", [(12, "ripe"), (28, "turning"), (50, "unripe")])
def test_ripeness_grade_follows_hue(hue, grade):
    m = run([synthetic_produce(hue)], {"variant": "ripeness"}).metrics
    assert m["ripeness"] == grade


def test_no_card_is_a_clear_error():
    img = np.full((480, 640, 3), (40, 90, 160), np.uint8)  # an orange-ish wall, no card anywhere
    with pytest.raises(ValueError, match="card"):
        run([img], {})
