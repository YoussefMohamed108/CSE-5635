"""Command-line entry point.

Usage (from the repository root):
    python -m projects.ar_guide.main IMAGE [--variant aruco|orb|multi] [--camera camera.json] [--out DIR]
    python -m projects.ar_guide.main --calibrate BOARD1.jpg BOARD2.jpg ... [--camera camera.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from cvkit import load_image

from .core import VARIANTS, calibrate_camera, run


def main() -> None:
    ap = argparse.ArgumentParser(description="AR Museum & Campus Guide")
    ap.add_argument("images", nargs="+", help="photo with a marker/label (or chessboard photos with --calibrate)")
    ap.add_argument("--variant", choices=VARIANTS, default=VARIANTS[0])
    ap.add_argument("--calibrate", action="store_true", help="calibrate from 9x6-inner-corner chessboard photos")
    ap.add_argument("--square-mm", type=float, default=25.0, help="chessboard square size (calibration)")
    ap.add_argument("--camera", default=None, help="camera.json with K and dist (written by --calibrate)")
    ap.add_argument("--out", default="outputs/ar_guide", help="output folder")
    args = ap.parse_args()

    if args.calibrate:
        K, dist, rms = calibrate_camera([load_image(p) for p in args.images], square_mm=args.square_mm)
        path = Path(args.camera or "camera.json")
        path.write_text(json.dumps({"K": K.tolist(), "dist": dist.tolist(), "rms_px": rms}, indent=1))
        print(f"RMS reprojection error {rms:.3f} px; saved {path}")
        return

    params = {"variant": args.variant}
    if args.camera:
        params.update({k: v for k, v in json.loads(Path(args.camera).read_text()).items() if k in ("K", "dist")})
    result = run([load_image(args.images[0])], params)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, (label, img) in enumerate(result.images):
        cv2.imwrite(str(out / f"{i:02d}_{label.lower().replace(' ', '_')}.png"), img)
    print(result.metrics)
    if result.notes:
        print(result.notes)


if __name__ == "__main__":
    main()
