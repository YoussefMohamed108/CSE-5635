"""Command-line entry point.

Usage (from the repository root):
    python -m projects.court_view.main IMAGE [IMAGE ...] [--variant template|colour|heatmap] [--out DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from cvkit import load_image

from .core import VARIANTS, run


def main() -> None:
    ap = argparse.ArgumentParser(description="Court Lines & Top-Down Tactical View")
    ap.add_argument("images", nargs="+", help="photo(s) from the same fixed camera (several frames only for --variant heatmap)")
    ap.add_argument("--variant", choices=VARIANTS, default=VARIANTS[0])
    ap.add_argument("--out", default="outputs/court_view", help="output folder")
    args = ap.parse_args()

    paths = args.images if isinstance(args.images, list) else [args.images]
    result = run([load_image(p) for p in paths], {"variant": args.variant})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, (label, img) in enumerate(result.images):
        cv2.imwrite(str(out / f"{i:02d}_{label.lower().replace(' ', '_')}.png"), img)
    print(result.metrics)
    if result.notes:
        print(result.notes)


if __name__ == "__main__":
    main()
