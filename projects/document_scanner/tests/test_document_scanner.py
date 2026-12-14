import numpy as np

from projects.document_scanner.core import order_corners, run
from projects.document_scanner.samples.make_sample import synthetic_page


def test_order_corners():
    pts = np.array([[10, 90], [100, 100], [5, 5], [95, 0]], np.float32)
    tl, tr, br, bl = order_corners(pts)
    assert tuple(tl) == (5, 5) and tuple(br) == (100, 100)
    assert tuple(tr) == (95, 0) and tuple(bl) == (10, 90)


def test_finds_page_and_rectifies():
    result = run([synthetic_page()], {"mode": "color"})
    assert result.metrics["corner_method"] == "contour"
    w, h = map(int, result.metrics["output_size"].split("x"))
    # the synthetic page is portrait, so the rectified scan should be portrait too
    assert h > w


def test_corners_match_ground_truth():
    from projects.document_scanner.core import DEFAULT_PARAMS, find_page_corners

    corners, method = find_page_corners(synthetic_page(), DEFAULT_PARAMS)
    truth = np.float32([[330, 60], [870, 110], [940, 860], [250, 830]])
    assert method == "contour"
    assert np.abs(corners - truth).max() < 12  # pixels, on a 1200x900 photo


def test_bw_mode_outputs_binary_scan():
    result = run([synthetic_page()], {"mode": "bw"})
    scan = result.images[1][1]
    assert set(np.unique(scan)).issubset({0, 255})


def test_hough_variant_finds_same_corners():
    from projects.document_scanner.core import DEFAULT_PARAMS, find_page_corners_hough

    found = find_page_corners_hough(synthetic_page(), DEFAULT_PARAMS)
    assert found is not None
    corners, method = found
    truth = np.float32([[330, 60], [870, 110], [940, 860], [250, 830]])
    assert method == "hough-lines"
    assert np.abs(corners - truth).max() < 15


def test_hough_survives_a_covered_corner():
    img = synthetic_page()
    import cv2

    cv2.circle(img, (940, 860), 70, (70, 55, 40), -1)  # hide the bottom-right corner
    result = run([img], {"variant": "hough", "mode": "color"})
    assert result.metrics["corner_method"] == "hough-lines"


def test_receipt_variant_is_binary():
    result = run([synthetic_page()], {"variant": "receipt"})
    assert set(np.unique(result.images[1][1])).issubset({0, 255})
