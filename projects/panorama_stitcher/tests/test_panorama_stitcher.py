import cv2
import numpy as np
import pytest

from projects.panorama_stitcher.core import VARIANTS, cylindrical_warp, run
from projects.panorama_stitcher.samples.make_sample import F_PX, synthetic_series


@pytest.fixture(scope="module")
def views():
    return synthetic_series()


def _inlier_pct(metric: str) -> float:
    return float(metric.split("=")[1].strip(" %"))


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_stitches_three_views(views, variant):
    result = run(views, {"variant": variant})
    pano = result.images[0][1]
    assert pano.shape[1] > 1.6 * views[0].shape[1]  # much wider than one photo
    assert _inlier_pct(result.metrics["pair_1_2"]) > 40
    assert _inlier_pct(result.metrics["pair_2_3"]) > 40


def test_two_images_are_enough(views):
    result = run(views[:2], {"variant": "planar"})
    assert "pair_1_2" in result.metrics and "pair_2_3" not in result.metrics


def test_planar_width_matches_rotation_geometry(views):
    # views at -25/0/+25 deg, half-FOV atan(320/600)=28.1 deg -> planar edge at f*tan(53.1 deg) each side
    w = int(run(views, {"variant": "planar"}).metrics["panorama_size"].split("x")[0])
    expected = 2 * F_PX * np.tan(np.deg2rad(25 + 28.07))
    assert abs(w - expected) / expected < 0.03


def test_cylindrical_recovers_focal_and_is_narrower(views):
    cyl = run(views, {"variant": "cylindrical"})
    planar = run(views, {"variant": "planar"})
    assert abs(cyl.metrics["focal_px"] - F_PX) / F_PX < 0.03
    # on a cylinder the width grows linearly with the angle instead of with tan(angle)
    w_cyl = int(cyl.metrics["panorama_size"].split("x")[0])
    w_planar = int(planar.metrics["panorama_size"].split("x")[0])
    expected = F_PX * np.deg2rad(50) + 2 * F_PX * np.arctan(320 / F_PX)
    assert abs(w_cyl - expected) / expected < 0.03
    assert w_cyl < 0.8 * w_planar


def test_cylindrical_warp_keeps_centre_column():
    img = np.zeros((100, 200, 3), np.uint8)
    img[:, 100] = 255
    out, mask = cylindrical_warp(img, 150.0)
    assert out[50, 100].max() == 255  # the optical centre does not move
    assert mask[0, 0] == 0  # corners curve inwards on a cylinder


def test_multiband_reduces_ghosting_of_a_moving_object(views):
    # a red "person" appears in photo 2 only, inside the overlap with photo 1
    moved = [v.copy() for v in views]
    cv2.rectangle(moved[1], (60, 300), (140, 420), (0, 0, 255), -1)

    def ghost_pixels(variant):
        b, g, r = [c.astype(int) for c in cv2.split(run(moved, {"variant": variant}).images[0][1])]
        redness = r - np.maximum(b, g)
        return int(((redness > 60) & (redness < 190)).sum())  # half-transparent red = ghost

    assert ghost_pixels("multiband") < 0.25 * ghost_pixels("planar")


def test_non_overlapping_photos_raise_a_clear_error():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    b = np.full((300, 400, 3), 127, np.uint8)
    with pytest.raises(ValueError, match="overlap"):
        run([a, b])
