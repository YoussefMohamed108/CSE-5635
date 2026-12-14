import numpy as np
import pytest

from projects.isp_demo.core import (
    VARIANTS, bayer_masks, demosaic_bilinear, demosaic_malvar, linear_to_srgb, run, simulate_raw, srgb_to_linear,
    DEFAULT_PARAMS,
)
from projects.isp_demo.samples.make_sample import test_chart as make_chart

CHART = make_chart()
GREY_PATCH = (slice(3 * 70 + 10, 3 * 70 + 35), slice(2 * 106 + 10, 3 * 106 - 10))  # a flat mid-grey ramp step


def test_bayer_pattern_is_rggb():
    r, g, b = bayer_masks(4, 4)
    assert r[0, 0] and g[0, 1] and g[1, 0] and b[1, 1]
    assert g.sum() == 2 * r.sum() == 2 * b.sum()  # half the photosites are green


def test_srgb_round_trip():
    x = np.linspace(0, 1, 50)
    assert np.allclose(linear_to_srgb(srgb_to_linear(x)), x, atol=1e-6)


@pytest.mark.parametrize("fn", [demosaic_bilinear, demosaic_malvar])
def test_demosaic_reproduces_a_flat_colour_exactly(fn):
    r, g, b = bayer_masks(32, 32)
    mosaic = np.where(r, 0.6, np.where(g, 0.4, 0.2)).astype(np.float32)
    out = fn(mosaic)
    assert np.allclose(out[4:-4, 4:-4], [0.2, 0.4, 0.6], atol=1e-5)  # BGR


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_outputs_all_stages(variant):
    r = run([CHART], {"variant": variant})
    assert [label[0] for label, _ in r.images[:4]] == ["1", "2", "3", "4"]
    assert r.metrics["psnr_vs_original_db"] > 15


def test_malvar_beats_bilinear():
    bil = run([CHART], {"variant": "bilinear"}).metrics["psnr_vs_original_db"]
    mal = run([CHART], {"variant": "malvar"}).metrics["psnr_vs_original_db"]
    assert mal > bil + 2  # dB


def test_night_mode_removes_noise_in_low_light():
    def patch_noise(variant):
        final = run([CHART], {"variant": variant, "light": "low"}).images[3][1]
        return final[GREY_PATCH].astype(np.float32).std(axis=(0, 1)).mean()
    assert patch_noise("night") < 0.5 * patch_noise("bilinear")


def test_white_balance_undoes_most_of_the_cast():
    gains = run([CHART], {}).metrics["wb_gains_bgr"]
    true = [1 / c for c in DEFAULT_PARAMS["cast"]]
    true = [t / true[1] for t in true]
    assert abs(gains[0] - true[0]) < 0.2 and abs(gains[2] - true[2]) < 0.2


def test_grey_input_is_treated_as_a_real_mosaic():
    raw = simulate_raw(CHART, DEFAULT_PARAMS)
    grey8 = np.clip((raw - 64) / (1023 - 64) * 255, 0, 255).astype(np.uint8)
    r = run([np.dstack([grey8] * 3)], {"variant": "malvar"})
    assert r.metrics["input"] == "mosaic image"
    assert "psnr_vs_original_db" not in r.metrics
