"""Create synthetic overhead coin photos for tests and the demo (no real coins needed from a clean clone).

Coins are drawn at true scale (PX_PER_MM) next to a 50 mm blue reference card, with metal colours,
a darker rim, embossed marks, soft shadows and sensor noise. Replace them with your own photos.

    python -m projects.coin_counter.samples.make_sample
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PX_PER_MM = 8.0
CARD_MM = 50.0
W, H = 1400, 1000

# BGR colours of the metals under neutral light
GOLD = (70, 170, 215)
SILVER = (185, 185, 190)
COPPER = (70, 115, 190)

# name: (diameter mm, ring colour, centre colour)
SPECS = {
    "1 EGP": (25.0, SILVER, GOLD),
    "50 pt": (23.0, GOLD, GOLD),
    "25 pt": (21.0, SILVER, SILVER),
    "10 pt": (19.0, SILVER, SILVER),
    "5 pt": (18.0, COPPER, COPPER),
}


def draw_coin(img: np.ndarray, centre: tuple[int, int], name: str, rng: np.random.Generator,
              px_per_mm: float = PX_PER_MM) -> None:
    d_mm, ring, centre_col = SPECS[name]
    r = d_mm * px_per_mm / 2
    cx, cy = centre
    cv2.circle(img, (int(cx + 4), int(cy + 5)), int(r), (185, 188, 190), -1, cv2.LINE_AA)  # soft shadow
    cv2.circle(img, (cx, cy), int(r), ring, -1, cv2.LINE_AA)
    if centre_col is not ring:
        cv2.circle(img, (cx, cy), int(0.66 * r), centre_col, -1, cv2.LINE_AA)
    rim = tuple(int(c * 0.85) for c in ring)  # raised rim catches less light
    cv2.circle(img, (cx, cy), int(r - 3), rim, 2, cv2.LINE_AA)
    for _ in range(6):  # embossed marks
        a = rng.uniform(0, 2 * np.pi)
        rr = rng.uniform(0.1, 0.5) * r
        p = (int(cx + rr * np.cos(a)), int(cy + rr * np.sin(a)))
        col = tuple(int(c * 0.8) for c in (centre_col if rr < 0.6 * r else ring))
        cv2.ellipse(img, p, (int(r * 0.12), int(r * 0.05)), float(np.degrees(a)), 0, 360, col, -1, cv2.LINE_AA)


def synthetic_coins(layout: dict[str, int] | None = None, touching: bool = False, seed: int = 0,
                    px_per_mm: float = PX_PER_MM, card: bool = True) -> tuple[np.ndarray, list[str]]:
    """Return (photo, list of coin names in it). ``touching`` packs coins in a tight cluster."""
    rng = np.random.default_rng(seed)
    layout = layout or {"1 EGP": 3, "50 pt": 2, "25 pt": 2, "10 pt": 2, "5 pt": 1}
    names = [n for n, k in layout.items() for _ in range(k)]
    rng.shuffle(names)
    img = np.full((H, W, 3), (222, 226, 228), np.uint8)  # plain paper
    if card:
        s = int(CARD_MM * px_per_mm)
        cv2.rectangle(img, (40, 40), (40 + s, 40 + s), (170, 90, 30), -1)
    placed: list[tuple[float, float, float]] = []
    for name in names:
        r = SPECS[name][0] * px_per_mm / 2
        for _ in range(5000):
            if touching and placed:
                # place against a random existing coin, at exactly r1 + r2 (+1 px)
                px, py, pr = placed[int(rng.integers(len(placed)))]
                a = rng.uniform(0, 2 * np.pi)
                cx, cy = px + (pr + r + 1) * np.cos(a), py + (pr + r + 1) * np.sin(a)
            else:
                cx, cy = rng.uniform(r + 480, W - r - 20), rng.uniform(r + 20, H - r - 20)
            if not (r + 20 < cx < W - r - 20 and r + 20 < cy < H - r - 20) or (card and cx - r < 40 + CARD_MM * px_per_mm + 30):
                continue
            gap = 0 if touching else 25
            if all(np.hypot(cx - x, cy - y) >= r + q + gap for x, y, q in placed):
                placed.append((cx, cy, r))
                break
        else:
            raise RuntimeError("could not place all coins")
    for (cx, cy, _), name in zip(placed, names):
        draw_coin(img, (int(cx), int(cy)), name, rng, px_per_mm)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return img, names


if __name__ == "__main__":
    here = Path(__file__).parent
    for name, kw in {"coins_scattered": {}, "coins_touching": {"touching": True, "seed": 3}}.items():
        img, coins = synthetic_coins(**kw)
        cv2.imwrite(str(here / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote", name, coins)
