"""Command-line entry point.

Usage (from the repository root):
    python -m projects.bubble_sheet_grader.main IMAGE [IMAGE ...] [--variant standard|review|analytics] [--key ABCDE...] [--out DIR]

Give several photos (e.g. samples/batch/*.jpg) for a class batch; analytics needs a batch.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from cvkit import load_image

from .core import VARIANTS, run
from .template import DEFAULT_KEY, N_QUESTIONS


def main() -> None:
    ap = argparse.ArgumentParser(description="Bubble-Sheet Exam Grader")
    ap.add_argument("images", nargs="+", help="photo(s) of filled sheets")
    ap.add_argument("--key", default=DEFAULT_KEY, help=f"{N_QUESTIONS} answers, e.g. {DEFAULT_KEY}")
    ap.add_argument("--variant", choices=VARIANTS, default=VARIANTS[0])
    ap.add_argument("--out", default="outputs/bubble_sheet_grader", help="output folder")
    args = ap.parse_args()

    paths = args.images if isinstance(args.images, list) else [args.images]
    result = run([load_image(p) for p in paths], {"variant": args.variant, "key": args.key})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, (label, img) in enumerate(result.images):
        cv2.imwrite(str(out / f"{i:02d}_{label.lower().replace(' ', '_')}.png"), img)
    print(result.metrics)
    if result.notes:
        print(result.notes)


if __name__ == "__main__":
    main()
