import cv2
import numpy as np
import pytest

from projects.id_rectifier.core import (
    VARIANTS, binarise, colour_cast, enhance_clahe, enhance_grayworld, enhance_retinex, illumination_spread, run,
)
from projects.id_rectifier.samples.make_sample import CARD_H, CARD_W, clean_card, harsh_light, harsh_light_photo, text_mask


def ink_f1(img: np.ndarray) -> float:
    """F1 between Otsu 'ink' and the true ink mask, with 2 px tolerance (a proxy for OCR accuracy)."""
    pred = binarise(img)
    truth = cv2.resize(text_mask(), img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    k = np.ones((5, 5), np.uint8)
    p = ((pred > 0) & (cv2.dilate(truth, k) > 0)).sum() / max((pred > 0).sum(), 1)
    r = ((truth > 0) & (cv2.dilate(pred, k) > 0)).sum() / max((truth > 0).sum(), 1)
    return 2 * p * r / (p + r + 1e-9)


LIT = harsh_light(clean_card(), (560, 620, 180))  # bad light on a card that is already flat and aligned


@pytest.mark.parametrize("variant", VARIANTS)
def test_pipeline_rectifies_to_a_landscape_card(variant):
    r = run([harsh_light_photo()], {"variant": variant})
    assert r.metrics["corner_method"] == "contour"
    w, h = map(int, r.metrics["output_size"].split("x"))
    assert abs(w / h - CARD_W / CARD_H) < 0.1


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_makes_the_light_more_even(variant):
    r = run([harsh_light_photo()], {"variant": variant})
    assert r.metrics["illumination_spread_after"] < r.metrics["illumination_spread_before"]


def test_retinex_removes_the_shadow_so_otsu_reads_the_ink():
    assert ink_f1(LIT) < 0.5  # raw: the shadowed half of the card turns black
    assert ink_f1(enhance_retinex(LIT, (0.02, 0.08, 0.25))) > 0.9


def test_global_fixes_do_not_remove_a_partial_shadow():
    assert ink_f1(enhance_grayworld(LIT)) < 0.5
    assert ink_f1(enhance_clahe(LIT, 3.0, 8)) < 0.5


def test_grayworld_removes_the_colour_cast():
    assert colour_cast(enhance_grayworld(LIT)) < 0.3 * colour_cast(LIT)


def test_clahe_keeps_colour_but_flattens_light():
    out = enhance_clahe(LIT, 3.0, 8)
    assert illumination_spread(out) < illumination_spread(LIT)
    assert abs(colour_cast(out) - colour_cast(LIT)) < 2  # works on L only
