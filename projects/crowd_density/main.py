"""Command-line entry point.

Usage (from the repository root):
    python -m projects.crowd_density.main IMAGE [--variant texture|blobs|cnn] [--px-per-m 50] [--head-px 13] [--out DIR]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2

from cvkit import load_image

from .core import VARIANTS, run


def main() -> None:
    ap = argparse.ArgumentParser(description="Crowd Density Estimator")
    ap.add_argument("images", help="input image path")
    ap.add_argument("--variant", choices=VARIANTS, default=VARIANTS[0])
    ap.add_argument("--px-per-m", type=float, default=50.0, help="pixels per metre on the ground at the crowd")
    ap.add_argument("--head-px", type=float, default=13.0, help="typical head diameter in pixels")
    ap.add_argument("--out", default="outputs/crowd_density", help="output folder")
    args = ap.parse_args()

    paths = args.images if isinstance(args.images, list) else [args.images]
    result = run([load_image(p) for p in paths], {"variant": args.variant, "px_per_m": args.px_per_m, "head_px": args.head_px})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, (label, img) in enumerate(result.images):
        name = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        cv2.imwrite(str(out / f"{i:02d}_{name}.png"), img)
    print(result.metrics)
    if result.notes:
        print(result.notes)


if __name__ == "__main__":
    main()
