"""Command-line entry point.

Usage (from the repository root):
    python -m projects.isp_demo.main IMAGE [--variant bilinear|malvar|night] [--light day|low] [--out DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from cvkit import load_image

from .core import VARIANTS, run


def main() -> None:
    ap = argparse.ArgumentParser(description="Build-Your-Own ISP")
    ap.add_argument("images", help="input image path")
    ap.add_argument("--variant", choices=VARIANTS, default=VARIANTS[0])
    ap.add_argument("--light", choices=["day", "low"], default="day", help="simulate a low-light capture")
    ap.add_argument("--out", default="outputs/isp_demo", help="output folder")
    args = ap.parse_args()

    paths = args.images if isinstance(args.images, list) else [args.images]
    result = run([load_image(p) for p in paths], {"variant": args.variant, "light": args.light})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, (label, img) in enumerate(result.images):
        cv2.imwrite(str(out / f"{i:02d}_{label.lower().replace(' ', '_')}.png"), img)
    print(result.metrics)
    if result.notes:
        print(result.notes)


if __name__ == "__main__":
    main()
