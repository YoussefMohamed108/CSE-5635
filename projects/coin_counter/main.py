"""Command-line entry point.

Usage (from the repository root):
    python -m projects.coin_counter.main IMAGE [--variant hough|watershed|colour] [--card-mm 50] [--out DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from cvkit import load_image

from .core import VARIANTS, run


def main() -> None:
    ap = argparse.ArgumentParser(description="Egyptian Coin Counter")
    ap.add_argument("images", help="input image path")
    ap.add_argument("--variant", choices=VARIANTS, default=VARIANTS[0])
    ap.add_argument("--card-mm", type=float, default=50.0, help="side of the square reference card in mm")
    ap.add_argument("--out", default="outputs/coin_counter", help="output folder")
    args = ap.parse_args()

    paths = args.images if isinstance(args.images, list) else [args.images]
    result = run([load_image(p) for p in paths], {"variant": args.variant, "card_mm": args.card_mm})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, (label, img) in enumerate(result.images):
        cv2.imwrite(str(out / f"{i:02d}_{label.lower().replace(' ', '_')}.png"), img)
    print(result.metrics)
    if result.notes:
        print(result.notes)


if __name__ == "__main__":
    main()
