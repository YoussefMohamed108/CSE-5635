import cv2
import numpy as np
import pytest

from projects.ar_guide.core import EXHIBITS, VARIANTS, calibrate_camera, detect_markers, run
from projects.ar_guide.samples.make_sample import (
    K, POSE_LABEL, POSE_SINGLE, POSES_MULTI, background, paste_planar, pose, scene_label, scene_multi, scene_single,
)

TRUE_K = {"K": K}


def test_aruco_pose_matches_the_true_camera():
    m = run([scene_single()], {"variant": "aruco", **TRUE_K}).metrics
    assert m["targets_found"] == 1
    t = m["targets"][0]
    assert abs(t["distance_mm"] - np.linalg.norm(POSE_SINGLE[1])) < 0.01 * np.linalg.norm(POSE_SINGLE[1])
    assert t["reproj_px"] < 1.0


def test_fov_guess_without_calibration_is_still_close():
    m = run([scene_single()], {"variant": "aruco"}).metrics  # 60 deg guess, true focal is 1100 px
    assert abs(m["targets"][0]["distance_mm"] - np.linalg.norm(POSE_SINGLE[1])) < 0.03 * 600


def test_baseline_uses_one_marker_multi_uses_all():
    assert run([scene_multi()], {"variant": "aruco"}).metrics["targets_found"] == 1
    m = run([scene_multi()], {"variant": "multi", **TRUE_K}).metrics
    assert [t["id"] for t in m["targets"]] == sorted(POSES_MULTI)
    for t in m["targets"]:
        assert abs(t["distance_mm"] - np.linalg.norm(POSES_MULTI[t["id"]][1])) < 15
    assert set(POSES_MULTI) <= set(EXHIBITS)  # every marker has its own overlay text


def test_orb_finds_the_label_without_any_marker():
    assert detect_markers(scene_label()) == []
    m = run([scene_label()], {"variant": "orb", **TRUE_K}).metrics
    assert m["targets_found"] == 1
    t = m["targets"][0]
    assert t["inliers"] >= 50
    assert abs(t["distance_mm"] - np.linalg.norm(POSE_LABEL[1])) < 0.02 * np.linalg.norm(POSE_LABEL[1])
    assert t["reproj_px"] < 2.0


@pytest.mark.parametrize("variant", VARIANTS)
def test_no_target_is_reported_not_crashed(variant):
    m = run([background(5)], {"variant": variant}).metrics
    assert m["targets_found"] == 0


def test_overlay_changes_the_image():
    img = scene_single()
    out = run([img], {}).images[0][1]
    assert np.abs(out.astype(int) - img.astype(int)).sum() > 0


def test_chessboard_calibration_recovers_the_focal_length():
    board = np.kron((np.indices((7, 10)).sum(axis=0) % 2) * 255, np.ones((60, 60))).astype(np.uint8)
    board = cv2.copyMakeBorder(board, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    board = cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)
    w, h = 12 * 25.0, 9 * 25.0  # 10x7 squares of 25 mm + a one-square white margin
    corners = np.float64([[-w / 2, h / 2, 0], [w / 2, h / 2, 0], [w / 2, -h / 2, 0], [-w / 2, -h / 2, 0]])
    views = []
    for tilt in [(0.3, 0.2, 0), (-0.3, 0.3, 0.1), (0.2, -0.4, -0.1), (-0.2, -0.2, 0.2), (0.4, 0.0, 0.0)]:
        img = background(0)
        paste_planar(img, board, corners, *pose(tilt, (0, 0, 700)))
        views.append(img)
    Kc, dist, rms = calibrate_camera(views, pattern=(9, 6), square_mm=25.0)
    assert abs(Kc[0, 0] - K[0, 0]) < 0.03 * K[0, 0]
    assert rms < 1.0
