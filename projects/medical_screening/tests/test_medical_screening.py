import json

import numpy as np
import pytest

from projects.medical_screening import core, model
from projects.medical_screening.core import VARIANTS, lung_fields, occlusion_map, opacity_score, run
from projects.medical_screening.samples.make_sample import synthetic_xray


@pytest.fixture(autouse=True)
def no_trained_model(monkeypatch):
    """Tests run against the classical fallback unless a test installs a model itself."""
    monkeypatch.setattr(core, "load_model", lambda kind: None)


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_returns_images_and_metrics(variant):
    result = run([synthetic_xray(True, seed=2)], {"variant": variant})
    assert result.images and result.metrics["variant"] == variant
    assert "not a diagnosis" in result.notes
    json.dumps(result.metrics)


def test_finds_two_lung_fields_and_ignores_outside_air():
    import cv2

    gray = cv2.cvtColor(cv2.resize(synthetic_xray(False, seed=1), (256, 256)), cv2.COLOR_BGR2GRAY)
    lungs, field = lung_fields(gray)
    n, _ = cv2.connectedComponents(field)
    assert n - 1 == 2
    assert field[0, 0] == 0 and field[128, 128] == 0  # not the background, not the spine
    assert 0.1 < (field > 0).mean() < 0.35


def test_opacity_score_separates_synthetic_cases():
    normal = [opacity_score(synthetic_xray(False, seed=s))[0] for s in range(8)]
    pneu = [opacity_score(synthetic_xray(True, seed=s))[0] for s in range(8)]
    assert np.mean(pneu) > np.mean(normal) + 0.4
    assert max(normal) < 0.5


def test_weighted_threshold_flags_at_least_as_many():
    imgs = [synthetic_xray(True, seed=s) for s in range(8)] + [synthetic_xray(False, seed=s) for s in range(8)]
    flags = {v: sum(run([im], {"variant": v}).metrics["flagged"] for im in imgs) for v in ("cnn", "weighted")}
    assert flags["weighted"] >= flags["cnn"]


def test_occlusion_hotspot_is_in_a_lung():
    img = synthetic_xray(True, seed=2)
    drops = occlusion_map(img, lambda ims: np.array([opacity_score(i)[0] for i in ims]), grid=8)
    gy, gx = np.unravel_index(int(np.argmax(drops)), drops.shape)
    assert drops.max() > 0.2
    assert 2 <= gy <= 6  # mid-chest rows, where the synthetic consolidation sits


def test_no_model_note_is_clear():
    result = run([synthetic_xray(False, seed=1)], {"variant": "cnn"})
    assert "not trained yet" in result.notes and result.metrics["model"] == "not trained yet"


def test_uses_exported_onnx_model_and_its_threshold(tmp_path, monkeypatch):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    # stand-in network: global average pool -> 3x2 matrix; brighter image -> higher "PNEUMONIA" logit
    W = np.array([[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]], np.float32)
    graph = helper.make_graph(
        [helper.make_node("GlobalAveragePool", ["image"], ["p"]), helper.make_node("Flatten", ["p"], ["f"]),
         helper.make_node("MatMul", ["f", "W"], ["logits"])],
        "dummy", [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["n", 3, 224, 224])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["n", 2])], [numpy_helper.from_array(W, "W")])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.save(m, tmp_path / "xray_cnn_weighted.onnx")
    (tmp_path / "xray_cnn_weighted.json").write_text(json.dumps(
        {"classes": ["NORMAL", "PNEUMONIA"], "input_size": 224, "threshold": 0.123}))
    monkeypatch.setattr(core, "load_model", lambda kind: model.load_model(kind, tmp_path))
    result = run([synthetic_xray(True, seed=2)], {"variant": "weighted"})
    assert result.metrics["scorer"] == "xray_cnn_weighted.onnx"
    assert result.metrics["threshold"] == 0.12
    assert "model" not in result.metrics


def test_rejects_unknown_variant():
    with pytest.raises(ValueError):
        run([synthetic_xray()], {"variant": "nope"})
