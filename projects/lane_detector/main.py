"""Command-line entry point.

Usage (from the repository root):
    python -m projects.lane_detector.main IMAGE [--variant hough|curved|night] [--out DIR]
    python -m projects.lane_detector.main --video CLIP.mp4 [--variant hough|night] [--out DIR]

The video mode applies temporal smoothing (``LaneTracker``) and reports the share of frames in
which both lanes were found, which is the metric quoted in the README.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from cvkit import load_image

from .core import DEFAULT_PARAMS, VARIANTS, LaneTracker, detect, draw_straight, run


def run_video(path: str, variant: str, out: Path) -> None:
    if variant == "curved":
        raise SystemExit("Video mode supports the straight-line variants (hough, night).")
    params = {**DEFAULT_PARAMS, "variant": variant}
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer = None
    tracker = LaneTracker()
    frames = both = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        det, _ = detect(frame, params)
        raw_found = (det["left"] is not None) + (det["right"] is not None)
        overlay, _ = draw_straight(frame, tracker.update(det), params)
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(out / f"lanes_{variant}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(overlay)
        frames += 1
        both += raw_found == 2
    cap.release()
    if writer is not None:
        writer.release()
    pct = 100 * both / frames if frames else 0
    print(f"{frames} frames, both lanes found (before smoothing) in {both} ({pct:.1f}%)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ring-Road Lane Detector")
    ap.add_argument("image", nargs="?", help="input image path")
    ap.add_argument("--video", help="process a whole video clip instead of one image")
    ap.add_argument("--variant", choices=VARIANTS, default=VARIANTS[0])
    ap.add_argument("--out", default="outputs/lane_detector", help="output folder")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.video:
        run_video(args.video, args.variant, out)
        return
    if not args.image:
        ap.error("give an IMAGE or --video CLIP")
    result = run([load_image(args.image)], {"variant": args.variant})
    for i, (label, img) in enumerate(result.images):
        cv2.imwrite(str(out / f"{i:02d}_{label.lower().replace(' ', '_')}.png"), img)
    print(result.metrics)
    if result.notes:
        print(result.notes)


if __name__ == "__main__":
    main()
