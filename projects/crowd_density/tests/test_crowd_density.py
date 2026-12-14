from pathlib import Path

import numpy as np
import pytest

from projects.crowd_density.core import VARIANTS, grid_cells, log_blobs, run, zone, DEFAULT_PARAMS
from projects.crowd_density.synthetic import crowd
from projects.crowd_density.train import density_map, fit_texture

SEED = 3  # same as samples/make_sample.py


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_returns_images(variant):
    img, _ = crowd(SEED)
    result = run([img], {"variant": variant})
    assert result.images and result.notes


@pytest.mark.parametrize("variant,tolerance", [("texture", 0.15), ("blobs", 0.05)])
def test_count_close_to_ground_truth(variant, tolerance):
    # the synthetic texture constant was fit on seeds 0-19; the shipped texture_calibration.json is fit on ShanghaiTech
    cal = Path(__file__).parents[1] / "models" / "texture_calibration_synthetic.json"
    for seed in (111, 112, 113):
        img, pts = crowd(seed)
        m = run([img], {"variant": variant, "calibration": str(cal)}).metrics
        assert abs(m["estimated_count"] - len(pts)) <= tolerance * len(pts)


def test_blobs_are_on_heads():
    img, pts = crowd(SEED)
    blobs = log_blobs(img, DEFAULT_PARAMS)
    d = np.hypot(blobs[:, None, 0] - pts[None, :, 0], blobs[:, None, 1] - pts[None, :, 1]).min(axis=1)
    assert np.median(d) < 2.0 and (d < DEFAULT_PARAMS["head_px"] / 2).mean() > 0.95


def test_hotspot_is_flagged_and_edges_are_safe():
    img, _ = crowd(SEED)
    m = run([img], {"variant": "blobs"}).metrics
    assert m["zones"]["overcrowded"] >= 1
    assert m["zones"]["safe"] > m["zones"]["caution"] + m["zones"]["overcrowded"]


def test_zone_thresholds():
    assert [zone(d, DEFAULT_PARAMS) for d in (0.5, 2.0, 3.9, 4.0)] == ["safe", "caution", "caution", "overcrowded"]


def test_grid_cells_cover_image_exactly():
    cells = grid_cells((480, 640, 3), 6)
    assert sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in cells) == 480 * 640
    assert len(cells) == 6 * 8


def test_density_map_sums_to_count():
    pts = np.array([[100, 100], [200, 150], [300, 300], [305, 302]], np.float32)
    assert density_map(pts, (480, 640)).sum() == pytest.approx(4, abs=0.05)


def test_texture_fit_recovers_a_known_constant():
    samples = [crowd(s) for s in (0, 1, 2)]
    k = fit_texture(samples, DEFAULT_PARAMS)
    assert 0.005 < k < 0.05


def test_cnn_without_model_says_not_trained(tmp_path):
    img, _ = crowd(SEED)
    result = run([img], {"variant": "cnn", "cnn_model": str(tmp_path / "missing.onnx")})
    assert result.metrics["model"] == "not trained yet" and "not trained yet" in result.notes


def test_cnn_variant_reads_onnx_contract(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    # a fake density net: a stride-8 conv with zero weights and bias 0.01 -> every output cell = 0.01
    W = np.zeros((1, 3, 8, 8), np.float32)
    B = np.array([0.01], np.float32)
    graph = helper.make_graph(
        [helper.make_node("Conv", ["input", "W", "B"], ["density"], kernel_shape=[8, 8], strides=[8, 8])],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [helper.make_tensor_value_info("density", TensorProto.FLOAT, [1, 1, "h8", "w8"])],
        [helper.make_tensor("W", TensorProto.FLOAT, W.shape, W.ravel()), helper.make_tensor("B", TensorProto.FLOAT, B.shape, B)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    path = tmp_path / "crowd_cnn.onnx"
    onnx.save(model, str(path))
    img, _ = crowd(SEED)  # 480x640 -> 60x80 output cells
    m = run([img], {"variant": "cnn", "cnn_model": str(path)}).metrics
    assert m["estimated_count"] == round(0.01 * 60 * 80)


def test_website_string_params_are_converted():
    img, _ = crowd(SEED)
    assert run([img], {"variant": "blobs", "head_px": "13", "px_per_m": "50"}).metrics["estimated_count"] > 100
