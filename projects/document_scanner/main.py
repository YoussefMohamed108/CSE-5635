"""Command-line entry point.

Usage (from the repository root):
    python -m projects.document_scanner.main IMAGE [--variant contour|hough|receipt] [--mode bw|color] [--out outputs/document_scanner]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from cvkit import load_image

from .core import VARIANTS, run


def main() -> None:
    ap = argparse.ArgumentParser(description="Document & ID Scanner")
    ap.add_argument("image", help="photo of a document taken at an angle")
    ap.add_argument("--variant", choices=VARIANTS, default=VARIANTS[0])
    ap.add_argument("--mode", choices=["bw", "color"], default="bw")
    ap.add_argument("--out", default="outputs/document_scanner", help="output folder")
    args = ap.parse_args()

    result = run([load_image(args.image)], {"mode": args.mode, "variant": args.variant})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, (label, img) in enumerate(result.images):
        cv2.imwrite(str(out / f"{i:02d}_{label.lower().replace(' ', '_')}.png"), img)
    print(result.metrics)
    print(result.notes)


if __name__ == "__main__":
    main()
