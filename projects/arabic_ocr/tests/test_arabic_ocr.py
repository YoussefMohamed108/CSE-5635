import json

import cv2
import numpy as np
import pytest

from projects.arabic_ocr import core, model
from projects.arabic_ocr.core import LETTERS, VARIANTS, binarize, hog, normalize_glyph, run, segment_letters
from projects.arabic_ocr.samples.make_sample import letter_sample, word_sample


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_returns_images_and_metrics(variant):
    img = word_sample() if variant == "word" else letter_sample()
    result = run([img], {"variant": variant})
    assert result.images and result.metrics["variant"] == variant
    json.dumps(result.metrics)


def test_binarize_handles_both_polarities():
    dark_on_light = letter_sample()
    light_on_dark = 255 - dark_on_light
    a, b = binarize(dark_on_light), binarize(light_on_dark)
    assert a[0, 0] == 0 and b[0, 0] == 0  # background is always black, ink white
    assert np.mean(a == b) > 0.97


def test_normalize_keeps_dots_and_centres_glyph():
    img = np.zeros((100, 100), np.uint8)
    cv2.rectangle(img, (30, 40), (70, 50), 255, -1)  # body
    cv2.circle(img, (50, 75), 4, 255, -1)  # a dot below, like baa
    g = normalize_glyph(img, ink_is_white=True)
    assert g.shape == (32, 32)
    rows = np.nonzero(g.max(1))[0]
    assert rows.max() - rows.min() > 12  # the dot is still there below the body


def test_hog_has_324_values_and_ignores_contrast():
    g = letter_sample()
    a = hog(normalize_glyph(g))
    b = hog((normalize_glyph(g) * 0.5).astype(np.uint8))  # fainter ink
    assert a.shape == (324,)
    assert np.allclose(a, b, atol=0.05)


def test_hog_svm_reads_the_bundled_letters(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "AHCD_SVM", tmp_path / "missing.npz")  # the font bootstrap, even after AHCD training
    d = np.load(core.FONT_SVM)
    preds, _ = core.classify_hog_svm(d["examples"])
    assert np.mean(np.array(preds) == d["example_labels"]) > 0.9


def test_word_is_read_right_to_left():
    result = run([word_sample((21, 2, 1))], {"variant": "word"})  # kaf, taa, baa
    assert result.metrics["letters"] == 3
    assert result.metrics["text"] == "كتب"


def test_connected_letters_are_cut_at_the_thin_joint():
    bw = np.zeros((60, 140), np.uint8)
    cv2.rectangle(bw, (10, 10), (50, 50), 255, -1)
    cv2.rectangle(bw, (90, 10), (130, 50), 255, -1)
    cv2.line(bw, (50, 48), (90, 48), 255, 2)  # the thin baseline that joins Arabic letters
    boxes = segment_letters(bw)
    assert len(boxes) == 2
    assert boxes[0][0] > boxes[1][0]  # right-most first


def test_cnn_without_model_says_so(monkeypatch):
    monkeypatch.setattr(core, "load_model", lambda: None)
    result = run([letter_sample()], {"variant": "cnn"})
    assert "not trained yet" in result.notes and result.metrics["model"] == "not trained yet"


def test_cnn_uses_an_exported_onnx_model(tmp_path, monkeypatch):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    # stand-in network: flatten the 32x32 glyph, multiply by a 1024x28 matrix that favours class 5
    W = np.zeros((1024, 28), np.float32)
    W[:, 5] = 1.0
    graph = helper.make_graph(
        [helper.make_node("Flatten", ["glyph"], ["f"]), helper.make_node("MatMul", ["f", "W"], ["logits"])],
        "dummy", [helper.make_tensor_value_info("glyph", TensorProto.FLOAT, ["n", 1, 32, 32])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["n", 28])], [numpy_helper.from_array(W, "W")])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.save(m, tmp_path / model.MODEL_FILE)
    (tmp_path / model.LABELS_FILE).write_text(json.dumps({"classes": [n for _, n in LETTERS]}))
    monkeypatch.setattr(core, "load_model", lambda: model.load_model(tmp_path))
    result = run([letter_sample()], {"variant": "cnn"})
    assert result.metrics["name"] == LETTERS[5][1]
    assert "CNN" in result.metrics["classifier"]


def test_rejects_unknown_variant():
    with pytest.raises(ValueError):
        run([letter_sample()], {"variant": "nope"})
