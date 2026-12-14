"""Command-line entry point.

Usage (from the repository root):
    # 1-3 still frames, same as the website
    python -m projects.vehicle_counter.main F1.jpg F2.jpg F3.jpg [--variant mog2|cnn|speed] [--out DIR]
    # a whole video: MOG2 learns the background online and every vehicle is counted once at the line
    python -m projects.vehicle_counter.main junction.mp4 [--variant mog2|cnn] [--line 0.5] [--mpp 0.05]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from cvkit import load_image

from .core import VARIANTS, count_video, run

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def video_frames(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame
    cap.release()


def main() -> None:
    ap = argparse.ArgumentParser(description="Cairo Junction Vehicle Counter")
    ap.add_argument("inputs", nargs="+", help="1-3 frames, or one video file")
    ap.add_argument("--variant", choices=VARIANTS, default=VARIANTS[0])
    ap.add_argument("--line", type=float, default=0.5, help="counting line, fraction of image height")
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--gap", type=int, default=1, help="video frames between the given stills")
    ap.add_argument("--mpp", type=float, default=0.05, help="metres per pixel on the road")
    ap.add_argument("--out", default="outputs/vehicle_counter", help="output folder")
    args = ap.parse_args()
    params = {"variant": args.variant, "line_frac": args.line, "fps": args.fps, "frame_gap": args.gap, "metres_per_px": args.mpp}

    if len(args.inputs) == 1 and Path(args.inputs[0]).suffix.lower() in VIDEO_EXT:
        cap = cv2.VideoCapture(args.inputs[0])
        params["fps"] = cap.get(cv2.CAP_PROP_FPS) or args.fps
        cap.release()
        print(json.dumps(count_video(video_frames(args.inputs[0]), params), indent=1))
        return

    result = run([load_image(p) for p in args.inputs], params)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, (label, img) in enumerate(result.images):
        cv2.imwrite(str(out / f"{i:02d}_{label.lower().replace(' ', '_').replace('(', '').replace(')', '')}.png"), img)
    print(result.metrics)
    print(result.notes)


if __name__ == "__main__":
    main()
