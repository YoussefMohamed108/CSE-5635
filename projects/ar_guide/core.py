"""AR Museum & Campus Guide: core pipeline.

Pipeline: camera intrinsics K -> find a known planar target -> 2D-3D correspondences -> solvePnP
(camera pose) -> project a 3D cube, axes and an info panel anchored to the target.

Pose estimation in one sentence: if we know where 4+ points are *on the object* (in mm) and where they
appear *in the photo* (in px), and we know the camera's K, then cv2.solvePnP finds the rotation and
translation of the object relative to the camera. Everything drawn afterwards uses cv2.projectPoints
with that pose, so it sticks to the object in 3D.

Variations (params["variant"]):
    aruco    baseline: an ArUco fiducial marker; its 4 corners are found by cv2.aruco.ArucoDetector and
             its id comes free with the detection.
    orb      natural marker: no special print, the exhibit label itself is the target. ORB keypoints
             are matched to a reference photo of the label, a RANSAC homography rejects bad matches, and
             the inliers give the 2D-3D correspondences.
    multi    every ArUco marker in the photo, each with its own pose and its own overlay (one per exhibit).

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cvkit import CVResult

VARIANTS = ["aruco", "orb", "multi"]
SAMPLES = Path(__file__).parent / "samples"

DEFAULT_PARAMS: dict[str, Any] = {
    "variant": "aruco",
    "marker_mm": 100.0,   # printed size of the black ArUco square
    "label_mm": 200.0,    # printed width of the exhibit label (orb)
    "fov_deg": None,      # horizontal field of view; None = 60 deg (typical phone) unless K is given
    "K": None,            # 3x3 intrinsics from calibrate_camera(); overrides fov_deg
    "dist": None,         # distortion coefficients from calibrate_camera()
    "min_inliers": 15,    # orb: fewer RANSAC inliers than this = "label not found"
}

# What each marker id stands for (the "database" of the guide)
EXHIBITS: dict[int, tuple[str, str]] = {
    0: ("Main Library", "Open 8:00-22:00"),
    1: ("Astrolabe, 1240 AD", "Brass, engraved"),
    2: ("CV Lab, Room 214", "Office hours Tue 2pm"),
    3: ("Cafeteria", "Lunch 12:00-15:00"),
}


# ---------------------------------------------------------------- 0. camera model
def intrinsics(shape: tuple[int, int], params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """K and distortion. Without a calibration, a pinhole guess from the field of view is close enough."""
    if params.get("K") is not None:
        dist = np.zeros(5) if params.get("dist") is None else np.asarray(params["dist"], np.float64)
        return np.asarray(params["K"], np.float64), dist
    h, w = shape
    fov = np.radians(params.get("fov_deg") or 60.0)
    f = (w / 2) / np.tan(fov / 2)
    return np.float64([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]), np.zeros(5)


def calibrate_camera(images: list[np.ndarray], pattern: tuple[int, int] = (9, 6), square_mm: float = 25.0):
    """Zhang's method: several photos of a printed chessboard -> K, distortion, RMS reprojection error.

    Run once per phone (``python -m projects.ar_guide.main --calibrate board1.jpg board2.jpg ...``),
    then pass K and dist to run() for accurate poses.
    """
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm
    obj_pts, img_pts = [], []
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, pattern)
        if ok:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
            obj_pts.append(objp)
            img_pts.append(corners)
    if len(obj_pts) < 3:
        raise ValueError(f"Chessboard found in only {len(obj_pts)} photos; need at least 3")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, images[0].shape[1::-1], None, None)
    return K, dist.ravel(), float(rms)


# ---------------------------------------------------------------- 1-2. targets and correspondences
def marker_object_points(size_mm: float) -> np.ndarray:
    """Marker corners in the marker frame, in ArUco's order TL, TR, BR, BL (x right, y up, z out)."""
    s = size_mm / 2
    return np.float32([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])


def detect_markers(img: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """All ArUco DICT_4X4_50 markers: [(id, 4x2 corners)], with sub-pixel corner refinement."""
    det_params = cv2.aruco.DetectorParameters()
    det_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), det_params)
    corners, ids, _ = detector.detectMarkers(img)
    if ids is None:
        return []
    return sorted(((int(i), c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners)), key=lambda t: t[0])


def match_label(img: np.ndarray, ref: np.ndarray, label_mm: float, min_inliers: int):
    """ORB + ratio test + RANSAC homography. Returns (object pts mm, image pts px, ref corners in img, n_inliers)."""
    orb = cv2.ORB_create(nfeatures=3000)
    g_ref, g_img = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k1, d1 = orb.detectAndCompute(g_ref, None)
    k2, d2 = orb.detectAndCompute(g_img, None)
    if d1 is None or d2 is None:
        return None
    # Lowe's ratio test: keep a match only if it is clearly better than the second-best candidate
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < min_inliers:
        return None
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if Hm is None or int(inl.sum()) < min_inliers:
        return None
    inl = inl.ravel().astype(bool)
    # reference pixel -> millimetres on the label, centred, y up (same convention as the marker)
    h, w = ref.shape[:2]
    mm_per_px = label_mm / w
    obj = np.column_stack([(src[inl, 0] - w / 2) * mm_per_px, (h / 2 - src[inl, 1]) * mm_per_px, np.zeros(inl.sum())])
    ref_corners = cv2.perspectiveTransform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), Hm)[0]
    return obj.astype(np.float32), dst[inl], ref_corners, int(inl.sum())


# ---------------------------------------------------------------- 3. pose
def solve_pose(obj: np.ndarray, img_pts: np.ndarray, K: np.ndarray, dist: np.ndarray, square: bool):
    """solvePnP. IPPE_SQUARE is the exact solver for the 4 corners of a square; IPPE for any planar set."""
    flag = cv2.SOLVEPNP_IPPE_SQUARE if square else cv2.SOLVEPNP_IPPE
    ok, rvec, tvec = cv2.solvePnP(obj, img_pts.astype(np.float32), K, dist, flags=flag)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts) ** 2, axis=1))))
    return rvec, tvec, err


# ---------------------------------------------------------------- 4. render
def _panel_image(title: str, text: str) -> np.ndarray:
    panel = np.full((240, 640, 3), (60, 35, 20), np.uint8)
    cv2.rectangle(panel, (0, 0), (639, 239), (0, 200, 255), 8)
    cv2.putText(panel, title, (24, 95), cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(panel, text, (24, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 220, 255), 2, cv2.LINE_AA)
    return panel


def draw_ar(img: np.ndarray, rvec, tvec, K, dist, size_mm: float, title: str, text: str,
            top_mm: float | None = None) -> np.ndarray:
    """A wireframe cube standing on the target, its axes, and an info panel floating above it in 3D.

    ``top_mm`` = distance from the target's centre to its top edge (default: half the size).
    """
    s = size_mm / 2
    out = img.copy()
    t = max(2, img.shape[1] // 450)
    # info panel: a rectangle in the target's plane, just above its top edge, tilted 30 deg towards the viewer
    pw, ph = size_mm * 1.6, size_mm * 0.6
    tilt = np.radians(30)
    y0 = (top_mm or s) * 1.1
    panel3d = np.float32([
        [-pw / 2, y0 + ph * np.cos(tilt), ph * np.sin(tilt)], [pw / 2, y0 + ph * np.cos(tilt), ph * np.sin(tilt)],
        [pw / 2, y0, 0], [-pw / 2, y0, 0],
    ])
    p2d, _ = cv2.projectPoints(panel3d, rvec, tvec, K, dist)
    panel = _panel_image(title, text)
    ph_, pw_ = panel.shape[:2]
    Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw_, 0], [pw_, ph_], [0, ph_]]), p2d.reshape(4, 2).astype(np.float32))
    warped = cv2.warpPerspective(panel, Hm, out.shape[1::-1])
    mask = cv2.warpPerspective(np.full((ph_, pw_), 255, np.uint8), Hm, out.shape[1::-1])
    out = np.where(mask[..., None] > 0, cv2.addWeighted(out, 0.15, warped, 0.85, 0), out)
    # cube: bottom face = the target square, top face 0.8 * size out of the plane (towards the camera)
    cube = np.float32([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])
    cube = np.vstack([cube, cube + [0, 0, size_mm * 0.8]])
    c2d, _ = cv2.projectPoints(cube, rvec, tvec, K, dist)
    c2d = c2d.reshape(-1, 2).astype(np.int32)
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
        cv2.line(out, tuple(map(int, c2d[a])), tuple(map(int, c2d[b])), (0, 255, 0) if b < 4 or a >= 4 else (255, 200, 0), t, cv2.LINE_AA)
    cv2.drawFrameAxes(out, K, dist, rvec, tvec, size_mm * 0.5, t)
    return out


# ---------------------------------------------------------------- run
def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    params = {**DEFAULT_PARAMS, **(params or {})}
    v = params["variant"]
    if v not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    img = images[0]
    K, dist = intrinsics(img.shape[:2], params)
    out = img.copy()
    found: list[dict[str, Any]] = []

    if v in ("aruco", "multi"):
        markers = detect_markers(img)
        if v == "aruco":
            markers = markers[:1]  # baseline: one marker, one overlay
        obj = marker_object_points(params["marker_mm"])
        for mid, corners in markers:
            pose = solve_pose(obj, corners, K, dist, square=True)
            if pose is None:
                continue
            rvec, tvec, err = pose
            if v == "multi":
                title, text = EXHIBITS.get(mid, (f"Marker {mid}", "No entry yet"))
            else:
                title, text = "You are here", f"Marker {mid}"
            out = draw_ar(out, rvec, tvec, K, dist, params["marker_mm"], title, text)
            found.append({"id": mid, "distance_mm": round(float(np.linalg.norm(tvec)), 1), "reproj_px": round(err, 3)})
    else:
        ref = params.get("reference")
        ref = ref if isinstance(ref, np.ndarray) else cv2.imread(str(SAMPLES / "exhibit_label.png"))
        if ref is None:
            raise ValueError("Reference label image missing: run python -m projects.ar_guide.samples.make_sample")
        m = match_label(img, ref, params["label_mm"], params["min_inliers"])
        if m is not None:
            obj, pts, ref_corners, n_in = m
            pose = solve_pose(obj, pts, K, dist, square=False)
            if pose is not None:
                rvec, tvec, err = pose
                cv2.polylines(out, [ref_corners.astype(np.int32)], True, (255, 0, 255), 3)
                top = params["label_mm"] * ref.shape[0] / ref.shape[1] / 2
                out = draw_ar(out, rvec, tvec, K, dist, params["label_mm"] * 0.5, *EXHIBITS[1], top_mm=top)
                found.append({"id": "label", "inliers": n_in, "distance_mm": round(float(np.linalg.norm(tvec)), 1),
                              "reproj_px": round(err, 3)})

    metrics: dict[str, Any] = {"variant": v, "targets_found": len(found), "focal_px": round(float(K[0, 0]), 1)}
    if found:
        # flat lists (not a list of dicts) so the website's metric table can show them directly
        metrics["ids"] = [f["id"] for f in found]
        metrics["distance_mm"] = [f["distance_mm"] for f in found]
        metrics["reproj_px"] = [f["reproj_px"] for f in found]
        if "inliers" in found[0]:
            metrics["inliers"] = found[0]["inliers"]
        metrics["mean_reproj_px"] = round(float(np.mean([f["reproj_px"] for f in found])), 3)
    notes = (f"Found {len(found)} target(s); overlays are anchored with solvePnP." if found
             else "No target found: make sure the marker/label is fully visible, flat and not too small.")
    return CVResult(images=[("AR overlay", out)], metrics=metrics, notes=notes)
