import cv2
import numpy as np
import pytest

from projects.vehicle_counter.core import VARIANTS, count_video, crossed, estimate_background, match, run
from projects.vehicle_counter.synthetic import background, frames

GAP = 4  # same as samples/make_sample.py
TRUE_CLASSES = {"car": 3, "bus/truck": 1, "motorbike": 1}


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_returns_images(variant):
    imgs, _ = frames(3, gap=GAP)
    result = run(imgs, {"variant": variant, "frame_gap": GAP})
    assert len(result.images) == 3 and result.notes


@pytest.mark.parametrize("n", [1, 2, 3])
def test_counts_and_size_classes_with_1_to_3_frames(n):
    imgs, _ = frames(3, gap=GAP)
    m = run(imgs[:n], {"variant": "mog2"}).metrics
    assert m["vehicles_in_last_frame"] == 5
    assert m["by_class"] == TRUE_CLASSES


def test_line_crossings_match_ground_truth():
    imgs, truth = frames(3, gap=GAP)
    line = 240
    down = up = 0
    for a, b in zip(truth[:-1], truth[1:]):
        for va, vb in zip(a, b):
            d = crossed(va["cy"], vb["cy"], line)
            down, up = down + (d > 0), up + (d < 0)
    m = run(imgs, {"variant": "mog2"}).metrics
    assert m["line_crossings"] == {"down": down, "up": up}


def test_speed_matches_calibrated_ground_truth():
    imgs, truth = frames(3, gap=GAP)
    params = {"variant": "speed", "frame_gap": GAP, "fps": 25.0, "metres_per_px": 0.05}
    m = run(imgs, params).metrics
    true_kmh = [abs(v["speed_px"]) * 0.05 * 25 * 3.6 for v in truth[0]]
    assert m["mean_speed_kmh"] == pytest.approx(np.mean(true_kmh), rel=0.05)
    assert m["max_speed_kmh"] == pytest.approx(max(true_kmh), rel=0.05)


def test_speed_needs_two_frames():
    imgs, _ = frames(1)
    result = run(imgs, {"variant": "speed"})
    assert "at least 2" in result.notes


def test_background_has_no_vehicles_and_keeps_lane_paint():
    imgs, _ = frames(3, gap=GAP)
    bg, _ = estimate_background(imgs)
    clean = background()
    diff = np.abs(bg.astype(int) - clean.astype(int)).max(axis=2)
    assert (diff > 40).mean() < 0.01  # under 1% of pixels differ from the empty road


def test_cnn_without_model_falls_back_to_size_rule(tmp_path):
    imgs, _ = frames(3, gap=GAP)
    result = run(imgs, {"variant": "cnn", "cnn_model": str(tmp_path / "missing.onnx")})
    assert "not trained yet" in result.notes
    assert result.metrics["by_class"] == TRUE_CLASSES


def test_cnn_variant_reads_onnx_contract(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    # a fake 3-class "CNN" that always answers class 1; classes come from vehicle_classes.json
    W = np.zeros((3, 3), np.float32)
    B = np.array([0.0, 5.0, 0.0], np.float32)
    graph = helper.make_graph(
        [helper.make_node("GlobalAveragePool", ["input"], ["p"]), helper.make_node("Flatten", ["p"], ["f"]),
         helper.make_node("Gemm", ["f", "W", "B"], ["logits"])],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, 96, 96])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", 3])],
        [helper.make_tensor("W", TensorProto.FLOAT, W.shape, W.ravel()), helper.make_tensor("B", TensorProto.FLOAT, B.shape, B)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    path = tmp_path / "vehicle_cnn.onnx"
    onnx.save(model, str(path))
    (tmp_path / "vehicle_classes.json").write_text('["bus", "tuktuk", "car"]')
    imgs, _ = frames(3, gap=GAP)
    m = run(imgs, {"variant": "cnn", "cnn_model": str(path)}).metrics
    assert m["classifier"] == "cnn" and m["by_class"] == {"tuktuk": 5}


def test_full_video_counts_each_vehicle_once():
    clip, _ = frames(60)
    result = count_video([background()] * 40 + clip)  # 40 empty frames to learn the road first
    assert result["total"] == 4  # the white car drives away from the line
    assert result["by_class"] == {"car": 2, "bus/truck": 1, "motorbike": 1}


def test_match_is_one_to_one():
    a = [{"centroid": (0, 0)}, {"centroid": (10, 0)}]
    b = [{"centroid": (1, 0)}, {"centroid": (11, 0)}, {"centroid": (500, 0)}]
    assert sorted(match(a, b, 50)) == [(0, 0), (1, 1)]


def test_crop_extraction_from_video(tmp_path):
    from projects.vehicle_counter.train import extract_crops

    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (640, 480))
    if not writer.isOpened():
        pytest.skip("no video writer in this OpenCV build")
    clip, _ = frames(20)
    for f in [background()] * 40 + clip:
        writer.write(f)
    writer.release()
    n = extract_crops(path, tmp_path / "crops", every=5, warmup=40)
    assert n >= 8  # ~4 sampled frames x 4-5 whole vehicles


def test_website_string_params_are_converted():
    imgs, _ = frames(3, gap=GAP)
    m = run(imgs, {"variant": "speed", "frame_gap": "4", "line_frac": "0.5"}).metrics
    assert m["mean_speed_kmh"] == pytest.approx(56.7, rel=0.05)


def test_cnn_other_class_is_not_counted(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    # a fake CNN that always answers "other" (not a motor vehicle): blobs are drawn but not counted
    W = np.zeros((3, 2), np.float32)
    B = np.array([0.0, 5.0], np.float32)
    graph = helper.make_graph(
        [helper.make_node("GlobalAveragePool", ["input"], ["p"]), helper.make_node("Flatten", ["p"], ["f"]),
         helper.make_node("Gemm", ["f", "W", "B"], ["logits"])],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, 96, 96])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", 2])],
        [helper.make_tensor("W", TensorProto.FLOAT, W.shape, W.ravel()), helper.make_tensor("B", TensorProto.FLOAT, B.shape, B)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    path = tmp_path / "vehicle_cnn.onnx"
    onnx.save(model, str(path))
    (tmp_path / "vehicle_classes.json").write_text('["car", "other"]')
    imgs, _ = frames(3, gap=GAP)
    result = run(imgs, {"variant": "cnn", "cnn_model": str(path)})
    assert result.metrics["by_class"] == {} and result.metrics["vehicles_in_last_frame"] == 0
    assert "not a vehicle" in result.notes


def test_prepare_merges_public_dataset_classes(tmp_path):
    from projects.vehicle_counter.train import prepare_dataset

    # MIO-TCD-like layout: train/<11 classes>/ plus an unlabelled test/ folder
    src = tmp_path / "input" / "MIO-TCD" / "train"
    names = {"car": 6, "pickup_truck": 4, "work_van": 5, "bus": 3, "articulated_truck": 3, "motorcycle": 5,
             "pedestrian": 2, "background": 3, "weird_class": 2}
    for name, n in names.items():
        (src / name).mkdir(parents=True)
        for k in range(n):
            cv2.imwrite(str(src / name / f"{k}.jpg"), np.zeros((8, 8, 3), np.uint8))
    (tmp_path / "input" / "MIO-TCD" / "test").mkdir()
    out = tmp_path / "crops"
    summary = prepare_dataset(tmp_path / "input", out, per_class=8, valid_frac=0.25)
    assert set(summary) == {"car", "van", "bus_truck", "motorbike", "other"}
    assert summary["car"] == {"train": 6, "valid": 2}  # 10 merged, capped at 8
    assert summary["bus_truck"]["train"] + summary["bus_truck"]["valid"] == 6
    assert len(list((out / "valid" / "van").iterdir())) == 1
