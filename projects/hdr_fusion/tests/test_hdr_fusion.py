import numpy as np
import pytest

from projects.hdr_fusion.core import VARIANTS, align_and_crop, clipped_pct, estimate_times, run, sort_by_brightness
from projects.hdr_fusion.samples.make_sample import TIMES, bracket

BRACKET = bracket()


def test_exposure_ratios_are_recovered_from_pixels_alone():
    t = estimate_times(sort_by_brightness(bracket(shake=False)), 2.2)
    truth = np.array(TIMES) / TIMES[1]
    assert np.allclose(t, truth, rtol=0.05)


def test_alignment_finds_the_hand_shake():
    _, max_shift = align_and_crop(sort_by_brightness(BRACKET))
    assert max_shift == 3  # the synthetic shots are shifted by up to 3 px


@pytest.mark.parametrize("variant", ["debevec", "mertens"])
def test_bracket_merges_reduce_clipping(variant):
    m = run(BRACKET, {"variant": variant}).metrics
    assert m["clipped_pct_input"] > 30
    assert m["clipped_pct_output"] < 0.5 * m["clipped_pct_input"]


def test_debevec_keeps_almost_nothing_clipped():
    assert run(BRACKET, {"variant": "debevec"}).metrics["clipped_pct_output"] < 1


def test_order_of_uploads_does_not_matter():
    a = run(BRACKET, {"variant": "mertens"}).images[1][1]
    b = run(BRACKET[::-1], {"variant": "mertens"}).images[1][1]
    assert np.abs(a.astype(int) - b.astype(int)).mean() < 1


def test_single_shot_cannot_recover_what_was_clipped():
    m = run([BRACKET[1]], {"variant": "single"}).metrics
    assert m["inputs"] == 1
    assert m["unrecoverable_pct"] == m["clipped_pct_input"]  # honest: tone mapping can't invent detail
    assert m["clipped_pct_output"] < m["clipped_pct_input"]


def test_single_lifts_the_shadows():
    mid = BRACKET[1]
    out = run([mid], {"variant": "single", "align": False}).images[1][1]
    wall = (slice(200, 600), slice(20, 360))  # the building in deep shadow
    assert out[wall].mean() > 2 * mid[wall].mean()


@pytest.mark.parametrize("variant", ["debevec", "mertens"])
def test_merges_need_a_bracket(variant):
    with pytest.raises(ValueError):
        run([BRACKET[1]], {"variant": variant})


def test_calibrated_response_also_runs():
    r = run(BRACKET, {"variant": "debevec", "crf": "calibrate"})
    assert r.metrics["clipped_pct_output"] < 5
    assert len(r.images) == 3


def test_clipped_pct_counts_blown_and_crushed():
    img = np.full((10, 10, 3), 128, np.uint8)
    img[:5] = 255
    img[5:6] = 0
    assert clipped_pct(img) == pytest.approx(60)
