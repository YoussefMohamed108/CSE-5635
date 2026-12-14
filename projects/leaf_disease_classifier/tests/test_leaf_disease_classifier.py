import json

import numpy as np
import pytest

from projects.leaf_disease_classifier import core, model
from projects.leaf_disease_classifier.core import VARIANTS, extract_features, run, segment_leaf
from projects.leaf_disease_classifier.samples.make_sample import CONDITIONS, synthetic_leaf


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_returns_images_and_metrics(variant):
    result = run([synthetic_leaf("leaf_spot", seed=1)], {"variant": variant})
    assert result.images and result.metrics["variant"] == variant
    json.dumps(result.metrics)  # the website needs plain JSON


def test_leaf_segmentation_covers_the_leaf_only():
    img = synthetic_leaf("healthy", seed=2)
    mask = segment_leaf(img)
    frac = (mask > 0).mean()
    assert 0.25 < frac < 0.6  # the procedural leaf covers roughly 40% of the frame
    assert mask[0, 0] == 0 and mask[-1, -1] == 0  # corners are background


def test_features_are_fixed_length_and_finite():
    f = extract_features(synthetic_leaf("blight", seed=3))
    assert f.shape == (36,) and np.isfinite(f).all()


@pytest.fixture
def procedural_bank(monkeypatch, tmp_path):
    """Use the procedural bootstrap bank even when a PlantVillage knn_bank.npz has been trained."""
    monkeypatch.setattr(core, "load_bank", lambda path=None: core._bank(str(tmp_path / "missing.npz"), 0.0))


def test_knn_baseline_separates_procedural_conditions(procedural_bank):
    # unseen seeds (the bank uses 1000+), 6 per condition
    correct = sum(run([synthetic_leaf(c, seed=7000 + s)]).metrics["prediction"] == c
                  for c in CONDITIONS for s in range(6))
    assert correct / (6 * len(CONDITIONS)) >= 0.85


def test_severity_orders_healthy_below_diseased():
    pct = {c: run([synthetic_leaf(c, seed=4)], {"variant": "severity"}).metrics["affected_pct"] for c in CONDITIONS}
    assert pct["healthy"] < 1.0
    assert all(pct[c] > pct["healthy"] + 1 for c in CONDITIONS if c != "healthy")


def test_cnn_without_model_falls_back_with_a_clear_note(tmp_path, monkeypatch, procedural_bank):
    monkeypatch.setattr(core, "load_model", lambda: None)
    result = run([synthetic_leaf("yellowing", seed=5)], {"variant": "cnn"})
    assert "not trained yet" in result.notes
    assert result.metrics["model"] == "not trained yet"
    assert result.metrics["prediction"] in CONDITIONS


def test_cnn_uses_an_exported_onnx_model(tmp_path, monkeypatch):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    # tiny stand-in network: global average pool -> linear layer over the RGB channels -> 2 logits
    w = numpy_helper.from_array(np.array([[5.0, 0.0], [0.0, 5.0], [0.0, 0.0]], np.float32), "W")
    graph = helper.make_graph(
        [helper.make_node("GlobalAveragePool", ["image"], ["p"]), helper.make_node("Flatten", ["p"], ["f"]),
         helper.make_node("MatMul", ["f", "W"], ["logits"])],
        "dummy", [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2])], [w])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.save(m, tmp_path / model.MODEL_FILE)
    (tmp_path / model.LABELS_FILE).write_text(json.dumps({"classes": ["red-ish", "green-ish"], "input_size": 224}))
    monkeypatch.setattr(core, "load_model", lambda: model.load_model(tmp_path))

    result = run([synthetic_leaf("healthy", seed=6)], {"variant": "cnn"})
    assert result.metrics["model"] == model.MODEL_FILE
    assert result.metrics["prediction"] == "green-ish"  # green channel dominates a healthy leaf


def test_rejects_unknown_variant():
    with pytest.raises(ValueError):
        run([synthetic_leaf()], {"variant": "nope"})
