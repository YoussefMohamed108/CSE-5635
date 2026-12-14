from pathlib import Path

import numpy as np
import pytest

from projects.deepfake_detector.core import (
    N_BINS,
    VARIANTS,
    crop,
    find_face,
    load_logreg,
    occlusion_map,
    run,
    spectrum_features,
)
from projects.deepfake_detector.synthetic import dataset, face_frame
from projects.deepfake_detector.train import fit_logreg, predict_logreg, roc_auc

SEED = 2  # same seed as samples/make_sample.py


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_returns_images(variant):
    result = run([face_frame(True, SEED)], {"variant": variant})
    assert result.images and result.notes


def test_face_is_found_near_the_centre():
    img = face_frame(False, SEED)
    (x, y, w, h), method = find_face(img)
    assert method == "skin-colour"
    assert w == h  # square crop
    assert abs((x + w / 2) - img.shape[1] / 2) < 0.15 * img.shape[1]


def test_spectrum_feature_shape():
    f = spectrum_features(face_frame(False, SEED))
    assert f.shape == (N_BINS,) and f[0] == 0  # relative to the lowest band


def test_fft_scores_fake_above_real():
    real = run([face_frame(False, SEED)], {"variant": "fft"}).metrics
    fake = run([face_frame(True, SEED)], {"variant": "fft"}).metrics
    assert real["verdict"] == "real" and fake["verdict"] == "fake"
    assert fake["fake_probability"] > real["fake_probability"]


def test_shipped_fft_weights_generalise_to_new_synthetic_frames():
    imgs, y = dataset(15, seed=7, size=(240, 320))  # seed not used for training
    model = load_logreg()
    from projects.deepfake_detector.core import fft_fake_probability

    p = np.array([fft_fake_probability(crop(i, find_face(i)[0]), model) for i in imgs])
    assert roc_auc(y, p) > 0.85


def test_cnn_without_model_says_not_trained(tmp_path):
    result = run([face_frame(False, SEED)], {"variant": "cnn", "cnn_model": str(tmp_path / "missing.onnx")})
    assert result.metrics["model"] == "not trained yet"
    assert "not trained yet" in result.notes


def _tiny_onnx(path: Path, fake_logit: float) -> None:
    """A 2-logit 'CNN' with the same input/output contract as train.py exports."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    W = np.zeros((3, 2), np.float32)
    B = np.array([0.0, fake_logit], np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["input"], ["pooled"]),
            helper.make_node("Flatten", ["pooled"], ["flat"]),
            helper.make_node("Gemm", ["flat", "W", "B"], ["logits"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, 224, 224])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", 2])],
        [helper.make_tensor("W", TensorProto.FLOAT, W.shape, W.ravel()), helper.make_tensor("B", TensorProto.FLOAT, B.shape, B)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))


def test_cnn_variant_reads_onnx_contract(tmp_path):
    path = tmp_path / "deepfake_cnn.onnx"
    _tiny_onnx(path, fake_logit=2.0)
    m = run([face_frame(False, SEED)], {"variant": "cnn", "cnn_model": str(path)}).metrics
    assert m["verdict"] == "fake"
    assert m["fake_probability"] == pytest.approx(1 / (1 + np.exp(-2.0)), abs=1e-3)


def test_occlusion_falls_back_to_fft_without_cnn(tmp_path):
    m = run([face_frame(True, SEED)], {"variant": "occlusion", "cnn_model": str(tmp_path / "none.onnx")}).metrics
    assert m["scored_by"].startswith("fft")


def test_occlusion_map_finds_the_region_the_scorer_uses():
    # a scorer that only looks at the top-left quadrant must light up only that quadrant
    face = np.full((128, 128, 3), 100, np.uint8)
    face[:64, :64] = 250  # covering any of this with the mean grey lowers the score

    def score(faces):
        return np.array([f[:64, :64].mean() / 255 for f in faces])

    heat, base = occlusion_map(face, score, patch_frac=0.25, stride_frac=0.125)
    assert base > 0.5
    assert heat[:64, :64].mean() > 5 * heat[64:, 64:].mean()


def test_roc_auc_and_logreg():
    assert roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-1, 1, (100, 3)), rng.normal(1, 1, (100, 3))])
    y = np.array([0] * 100 + [1] * 100, np.float32)
    model = fit_logreg(X, y, steps=500)
    assert ((predict_logreg(model, X) >= 0.5) == y).mean() > 0.85
