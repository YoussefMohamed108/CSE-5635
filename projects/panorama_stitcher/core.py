"""Campus Panorama Stitcher: core pipeline.

Baseline pipeline (variant ``planar``):
    1. SIFT keypoints + descriptors     scale- and rotation-invariant corners, so the same window corner
                                         is found in both photos even if the zoom or tilt changed
    2. k-NN matching + Lowe ratio test  keep a match only if its best neighbour is clearly better than the
                                         second best (d1 < 0.75 * d2): repetitive windows are ambiguous
    3. RANSAC homography                fit H from random 4-match samples, keep the H most matches agree
                                         with; the agreeing matches are the *inliers* (the metric)
    4. chain to the middle image        H(i -> middle) = product of neighbour homographies, so error
                                         spreads to both sides instead of piling up at one end
    5. inverse warping                  cv2.warpPerspective computes, for every *output* pixel, where it
                                         comes from in the source (no holes, unlike forward mapping)
    6. feather blending                 weight each image by distance to its own border, so overlaps fade

Variations (``params["variant"]``):
    planar       baseline above.
    cylindrical  Project every photo onto a cylinder first. For a camera turning on the spot, a rotation
                 becomes a pure *horizontal shift* on the cylinder, so we only estimate a translation and
                 the edges are not stretched (planar panoramas explode beyond ~120 degrees).
    multiband    Same geometry as planar, but Laplacian-pyramid (multi-band) blending: low frequencies
                 (exposure, sky colour) are mixed over a wide band and high frequencies (edges) over a
                 narrow one, which hides exposure seams without ghosting fine detail.

``run`` is the single entry point shared by the CLI (main.py) and the website (api.py).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from cvkit import CVResult
from cvkit.io import resize_max_side

VARIANTS = ["planar", "cylindrical", "multiband"]
DEFAULT_PARAMS: dict[str, Any] = {
    "variant": VARIANTS[0],
    "ratio": 0.75,  # Lowe's ratio test
    "ransac_px": 4.0,  # max reprojection error for a match to count as an inlier
    "max_side": 1000,  # work on downscaled copies: SIFT on 12 MP photos is slow and not more accurate here
    "focal_px": 0,  # cylindrical only; 0 = estimate from the homographies
    "levels": 5,  # multiband only: pyramid levels
}
MAX_CANVAS_PIXELS = 40_000_000  # a degenerate homography can ask for a gigantic canvas


# --------------------------------------------------------------------------- features and matching
def detect(img: np.ndarray) -> tuple[list, np.ndarray]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=4000)
    return sift.detectAndCompute(gray, None)


def match_pair(feat_a, feat_b, ratio: float) -> list:
    """Brute-force L2 k-NN (k=2) + Lowe's ratio test. Returns DMatch list (query = a, train = b)."""
    (_, da), (_, db) = feat_a, feat_b
    if da is None or db is None or len(da) < 2 or len(db) < 2:
        return []
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    return [m for m, n in (p for p in knn if len(p) == 2) if m.distance < ratio * n.distance]


def pair_homography(feat_a, feat_b, params: dict[str, Any]) -> tuple[np.ndarray, list, np.ndarray]:
    """Homography mapping image *b* into image *a*'s coordinates, with RANSAC.

    Returns (H, good matches, inlier mask). Raises ValueError when the photos do not overlap enough.
    """
    good = match_pair(feat_a, feat_b, params["ratio"])
    if len(good) < 8:
        raise ValueError(f"Only {len(good)} good matches between neighbouring photos; they need ~40% overlap.")
    pts_a = np.float32([feat_a[0][m.queryIdx].pt for m in good])
    pts_b = np.float32([feat_b[0][m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(pts_b, pts_a, cv2.RANSAC, params["ransac_px"])
    if H is None:
        raise ValueError("RANSAC could not fit a homography between neighbouring photos.")
    return H, good, mask.ravel().astype(bool)


# --------------------------------------------------------------------------- canvas + warping
def chain_to_reference(pair_H: list[np.ndarray], n: int, ref: int) -> list[np.ndarray]:
    """Turn neighbour homographies H[i] (image i+1 -> image i) into transforms image k -> reference."""
    T = [np.eye(3) for _ in range(n)]
    for k in range(ref + 1, n):
        T[k] = T[k - 1] @ pair_H[k - 1]
    for k in range(ref - 1, -1, -1):
        T[k] = T[k + 1] @ np.linalg.inv(pair_H[k])
    return T


def canvas_for(images: list[np.ndarray], transforms: list[np.ndarray]) -> tuple[np.ndarray, tuple[int, int]]:
    """Bounding box of all warped image corners -> (translation that makes it start at 0,0, size)."""
    corners = []
    for img, T in zip(images, transforms):
        h, w = img.shape[:2]
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        corners.append(cv2.perspectiveTransform(c, T))
    pts = np.concatenate(corners).reshape(-1, 2)
    x0, y0 = np.floor(pts.min(axis=0))
    x1, y1 = np.ceil(pts.max(axis=0))
    w, h = int(x1 - x0), int(y1 - y0)
    if w * h > MAX_CANVAS_PIXELS or w <= 0 or h <= 0:
        raise ValueError("The panorama would be enormous (the pan is too wide for a flat projection). "
                         "Try the cylindrical variation.")
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    return shift, (w, h)


def warp_all(images, transforms, size) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Inverse-warp every image and its validity mask onto the shared canvas."""
    warped, masks = [], []
    for img, T in zip(images, transforms):
        warped.append(cv2.warpPerspective(img, T, size, flags=cv2.INTER_LINEAR))
        full = np.full(img.shape[:2], 255, np.uint8)
        masks.append(cv2.warpPerspective(full, T, size, flags=cv2.INTER_NEAREST))
    return warped, masks


# --------------------------------------------------------------------------- blending
def feather_weights(masks: list[np.ndarray]) -> list[np.ndarray]:
    """Weight = distance to the nearest border of that image (cv2.distanceTransform), so it is 0 at the
    edge and grows inwards: in an overlap the image whose centre is closer dominates, smoothly."""
    return [cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 5) for m in masks]


def feather_blend(warped, masks) -> np.ndarray:
    weights = feather_weights(masks)
    total = np.zeros(warped[0].shape, np.float32)
    wsum = np.zeros(warped[0].shape[:2], np.float32)
    for img, w in zip(warped, weights):
        total += img.astype(np.float32) * w[..., None]
        wsum += w
    return np.uint8(np.clip(total / np.maximum(wsum, 1e-6)[..., None], 0, 255))


def extend_beyond_border(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill the black area outside a warped photo with smeared copies of its own border colours.

    Pyramid levels blur across the photo's border; without this the black canvas would leak in as a
    dark halo. Normalised convolution: blur(img * mask) / blur(mask), at growing radii.
    """
    out = img.astype(np.float32)
    have = (valid > 0).astype(np.float32)
    for k in (9, 33, 129, 513):
        num = cv2.blur(out * have[..., None], (k, k))
        den = cv2.blur(have, (k, k))
        fill = (have == 0) & (den > 1e-3)
        out[fill] = num[fill] / den[fill][:, None]
        have[fill] = 1.0
    return out


def multiband_blend(warped, masks, levels: int) -> np.ndarray:
    """Burt & Adelson multi-band blending.

    1. Seam masks: each canvas pixel belongs to the image with the largest feather weight (hard cut).
    2. Build a Laplacian pyramid of every image (band-pass detail layers + a coarse base) and a
       Gaussian pyramid of every seam mask (the mask gets blurrier at coarser levels).
    3. Blend each level with its own blurred mask and collapse the pyramid. Coarse levels use very
       blurry masks, so brightness differences are spread over a wide region; fine levels use sharp
       masks, so edges are not doubled.
    """
    weights = feather_weights(masks)
    stack = np.stack(weights)
    owner = np.argmax(stack, axis=0)
    covered = stack.max(axis=0) > 0
    seams = [((owner == i) & covered).astype(np.float32) for i in range(len(warped))]

    # pad to a multiple of 2**levels so pyrDown/pyrUp sizes line up
    h, w = warped[0].shape[:2]
    m = 2 ** levels
    H, W = (h + m - 1) // m * m, (w + m - 1) // m * m

    def pad(a):
        return cv2.copyMakeBorder(a, 0, H - h, 0, W - w, cv2.BORDER_REPLICATE)

    blended = None
    norm = None
    for img, seam, valid in zip(warped, seams, masks):
        g = pad(extend_beyond_border(img, valid))
        gm = pad(seam)
        gauss = [g]
        for _ in range(levels):
            gauss.append(cv2.pyrDown(gauss[-1]))
        lap = [gauss[i] - cv2.pyrUp(gauss[i + 1], dstsize=gauss[i].shape[1::-1]) for i in range(levels)]
        lap.append(gauss[-1])
        wts = [gm]
        for _ in range(levels):
            wts.append(cv2.pyrDown(wts[-1]))
        if blended is None:
            blended = [l * wt[..., None] for l, wt in zip(lap, wts)]
            norm = list(wts)
        else:
            for i in range(levels + 1):
                blended[i] += lap[i] * wts[i][..., None]
                norm[i] += wts[i]
    bands = [b / np.maximum(n, 1e-6)[..., None] for b, n in zip(blended, norm)]
    out = bands[-1]
    for i in range(levels - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=bands[i].shape[1::-1]) + bands[i]
    out = np.clip(out[:h, :w], 0, 255).astype(np.uint8)
    any_valid = np.any(np.stack(masks) > 0, axis=0)
    out[~any_valid] = 0
    return out


# --------------------------------------------------------------------------- cylindrical
def _pick(v1: float, v2: float, d1: float, d2: float) -> float | None:
    if v1 < v2:
        v1, v2 = v2, v1
    if v1 > 0 and v2 > 0:
        return float(np.sqrt(v1 if abs(d1) > abs(d2) else v2))
    return float(np.sqrt(v1)) if v1 > 0 else None


def focals_from_homography(H: np.ndarray) -> tuple[float | None, float | None]:
    """Focal lengths of the two cameras from a rotation homography H = K1 R K0^-1.

    Same closed form as OpenCV's stitching module (detail::focalsFromHomography): because R is
    orthonormal, its first two rows/columns must have equal length and be perpendicular, which gives
    two equations in f. H must be expressed in image-centred coordinates (principal point at 0,0).
    """
    h = (H / H[2, 2]).ravel()
    d1, d2 = h[6] * h[7], (h[7] - h[6]) * (h[7] + h[6])
    v1 = -(h[0] * h[1] + h[3] * h[4]) / d1 if d1 else -1.0
    v2 = (h[0] ** 2 + h[3] ** 2 - h[1] ** 2 - h[4] ** 2) / d2 if d2 else -1.0
    f1 = _pick(v1, v2, d1, d2)
    d1, d2 = h[0] * h[3] + h[1] * h[4], h[0] ** 2 + h[1] ** 2 - h[3] ** 2 - h[4] ** 2
    v1 = -h[2] * h[5] / d1 if d1 else -1.0
    v2 = (h[5] ** 2 - h[2] ** 2) / d2 if d2 else -1.0
    f0 = _pick(v1, v2, d1, d2)
    return f0, f1


def estimate_focal(pair_H: list[np.ndarray], shape: tuple[int, ...], fallback: float) -> float:
    """Median focal length over all neighbour homographies (falls back to ~0.8 x width)."""
    h, w = shape[:2]
    C = np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1]], np.float64)
    focals = []
    for H in pair_H:
        f0, f1 = focals_from_homography(np.linalg.inv(C) @ H @ C)  # move the origin to the image centre
        if f0 and f1:
            focals.append(np.sqrt(f0 * f1))
    return float(np.median(focals)) if focals else fallback


def cylindrical_warp(img: np.ndarray, f: float) -> tuple[np.ndarray, np.ndarray]:
    """Map the photo onto a cylinder of radius f (inverse mapping with cv2.remap).

    An output column at angle theta = (x - cx) / f comes from x = f * tan(theta) + cx in the photo;
    heights are scaled by 1 / cos(theta) because rays to the edge of a flat sensor are longer.
    """
    h, w = img.shape[:2]
    cx, cy = w / 2, h / 2
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    theta = (xs - cx) / f
    height = (ys - cy) / f
    map_x = (f * np.tan(theta) + cx).astype(np.float32)
    map_y = (f * height / np.cos(theta) + cy).astype(np.float32)
    out = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = cv2.remap(np.full((h, w), 255, np.uint8), map_x, map_y, cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_CONSTANT)
    # trim the 1-px interpolation fringe so the feather weights start inside real pixels
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    return out, mask


def pair_translation(feat_a, feat_b, params) -> tuple[np.ndarray, list, np.ndarray]:
    """On the cylinder neighbours differ by a shift: RANSAC a similarity, keep only its translation."""
    good = match_pair(feat_a, feat_b, params["ratio"])
    if len(good) < 8:
        raise ValueError(f"Only {len(good)} good matches between neighbouring photos; they need ~40% overlap.")
    pts_a = np.float32([feat_a[0][m.queryIdx].pt for m in good])
    pts_b = np.float32([feat_b[0][m.trainIdx].pt for m in good])
    A, mask = cv2.estimateAffinePartial2D(pts_b, pts_a, method=cv2.RANSAC, ransacReprojThreshold=params["ransac_px"])
    if A is None:
        raise ValueError("RANSAC could not align neighbouring photos on the cylinder.")
    inl = mask.ravel().astype(bool)
    shift = np.median(pts_a[inl] - pts_b[inl], axis=0)  # robust translation from the inliers only
    T = np.array([[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1]], np.float64)
    return T, good, inl


# --------------------------------------------------------------------------- entry point
def run(images: list[np.ndarray], params: dict[str, Any] | None = None) -> CVResult:
    """Stitch 2-6 overlapping photos, given left to right."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    if params["variant"] not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if len(images) < 2:
        raise ValueError("Give at least 2 overlapping photos, left to right.")
    imgs = [resize_max_side(im, int(params["max_side"]))[0] for im in images]
    feats = [detect(im) for im in imgs]
    n, ref = len(imgs), len(imgs) // 2

    # Step 3 on every neighbouring pair (image i+1 -> image i)
    pair_H, pair_info = [], []
    for i in range(n - 1):
        H, good, inl = pair_homography(feats[i], feats[i + 1], params)
        pair_H.append(H)
        pair_info.append((good, inl))

    focal = None
    if params["variant"] == "cylindrical":
        focal = float(params["focal_px"]) or estimate_focal(pair_H, imgs[0].shape, fallback=0.8 * imgs[0].shape[1])
        cyl = [cylindrical_warp(im, focal) for im in imgs]
        work = [c[0] for c in cyl]
        feats_c = [detect(im) for im in work]
        pair_T, pair_info = [], []
        for i in range(n - 1):
            T, good, inl = pair_translation(feats_c[i], feats_c[i + 1], params)
            pair_T.append(T)
            pair_info.append((good, inl))
        transforms = chain_to_reference(pair_T, n, ref)
        shift, size = canvas_for(work, transforms)
        transforms = [shift @ T for T in transforms]
        warped, masks = [], []
        for (im, m), T in zip(cyl, transforms):
            warped.append(cv2.warpPerspective(im, T, size))
            masks.append(cv2.warpPerspective(m, T, size, flags=cv2.INTER_NEAREST))
        pano = feather_blend(warped, masks)
        match_imgs, match_feats = work, feats_c
    else:
        transforms = chain_to_reference(pair_H, n, ref)
        shift, size = canvas_for(imgs, transforms)
        transforms = [shift @ T for T in transforms]
        warped, masks = warp_all(imgs, transforms, size)
        pano = multiband_blend(warped, masks, int(params["levels"])) if params["variant"] == "multiband" \
            else feather_blend(warped, masks)
        match_imgs, match_feats = imgs, feats

    pano = crop_to_content(pano, masks)

    # metric: RANSAC inlier ratio of every neighbouring pair, e.g. "142/158 = 89.9%"
    ratios = {}
    for i, (good, inl) in enumerate(pair_info):
        ratios[f"pair_{i + 1}_{i + 2}"] = f"{int(inl.sum())}/{len(good)} = {100 * inl.mean():.1f}%"
    good, inl = pair_info[0]
    vis = cv2.drawMatches(match_imgs[0], match_feats[0][0], match_imgs[1], match_feats[1][0],
                          [m for m, keep in zip(good, inl) if keep][:80], None,
                          matchColor=(0, 255, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    metrics: dict[str, Any] = {"variant": params["variant"], "images": n, **ratios,
                               "panorama_size": f"{pano.shape[1]}x{pano.shape[0]}"}
    if focal is not None:
        metrics["focal_px"] = round(focal, 1)
    return CVResult(
        images=[("Panorama", pano), ("Inlier matches (photos 1-2)", vis)],
        metrics=metrics,
        notes=f"Stitched {n} photos onto photo {ref + 1} ({params['variant']}).",
    )


def crop_to_content(pano: np.ndarray, masks: list[np.ndarray]) -> np.ndarray:
    """Cut away rows/columns that no photo covers."""
    covered = np.any(np.stack(masks) > 0, axis=0)
    ys, xs = np.nonzero(covered)
    return pano[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
