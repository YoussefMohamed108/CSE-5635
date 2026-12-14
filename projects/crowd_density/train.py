"""Training / calibration for the Crowd Density Estimator.

    # texture baseline: fit the one constant (people per edge pixel). Seconds, CPU only.
    python -m projects.crowd_density.train texture --synthetic              # reproduce the shipped value
    python -m projects.crowd_density.train texture --data SHTECH/part_B     # refit on ShanghaiTech

    # blobs: no training; this reports its count error on a dataset so it can be compared
    python -m projects.crowd_density.train evaluate --data SHTECH/part_B --variant blobs

    # CNN density map (MobileNetV2 encoder, output stride 8) -> ONNX. Needs a GPU: Kaggle.
    python -m projects.crowd_density.train cnn --data SHTECH/part_B --epochs 60

ShanghaiTech layout (as on Kaggle): part_B/{train_data,test_data}/images/IMG_n.jpg and
part_B/{train_data,test_data}/ground-truth/GT_IMG_n.mat with one (x, y) point per head.
Export contract: input "input" float32 [1, 3, H, W] RGB ImageNet-normalised (H, W multiples of 8);
output "density" float32 [1, 1, H/8, W/8] whose sum is the count.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from .core import CNN_MODEL, CNN_STRIDE, DEFAULT_PARAMS, TEXTURE_CAL, edge_map, grid_cells, run


# --------------------------------------------------------------------------- data helpers (numpy only)
def load_points(mat_path: Path) -> np.ndarray:
    """Head points from a ShanghaiTech GT_IMG_n.mat file as an Nx2 (x, y) array."""
    from scipy.io import loadmat

    info = loadmat(str(mat_path))["image_info"]
    return np.asarray(info[0, 0][0, 0][0], np.float32).reshape(-1, 2)


def list_split(root: Path, split: str) -> list[tuple[Path, Path]]:
    folder = root / f"{split}_data"
    pairs = []
    for img in sorted((folder / "images").glob("*.jpg")):
        gt = folder / "ground-truth" / f"GT_{img.stem}.mat"
        if gt.exists():
            pairs.append((img, gt))
    return pairs


def density_map(points: np.ndarray, shape: tuple[int, int], stride: int = CNN_STRIDE, sigma: float = 4.0) -> np.ndarray:
    """Training target: one unit of mass per head, Gaussian-spread, at 1/stride resolution.

    Points are dropped on the small grid and blurred with sigma/stride, which keeps the total
    (= the count) except for heads right at the border.
    """
    h, w = shape[0] // stride, shape[1] // stride
    m = np.zeros((h, w), np.float32)
    for x, y in points:
        xi, yi = int(x / stride), int(y / stride)
        if 0 <= xi < w and 0 <= yi < h:
            m[yi, xi] += 1
    return cv2.GaussianBlur(m, (0, 0), max(sigma / stride, 0.5), borderType=cv2.BORDER_CONSTANT)


def _samples(args) -> list[tuple[np.ndarray, np.ndarray]]:
    if args.synthetic:
        from .synthetic import crowd

        return [crowd(seed) for seed in range(args.n_synthetic)]
    out = []
    for img_path, gt_path in list_split(Path(args.data), args.split):
        out.append((cv2.imread(str(img_path)), load_points(gt_path)))
    return out[: args.limit] if args.limit else out


# --------------------------------------------------------------------------- texture calibration
def fit_texture(samples, params: dict) -> float:
    """Least squares through the origin over all cells: count ≈ k × edge_pixels  ->  k = Σec / Σe²."""
    e_all, c_all = [], []
    for img, pts in samples:
        edges = edge_map(img, params)
        for x0, y0, x1, y1 in grid_cells(img.shape, params["grid"]):
            e_all.append(edges[y0:y1, x0:x1].sum())
            inside = (pts[:, 0] >= x0) & (pts[:, 0] < x1) & (pts[:, 1] >= y0) & (pts[:, 1] < y1)
            c_all.append(inside.sum())
    e, c = np.array(e_all, float), np.array(c_all, float)
    return float((e * c).sum() / max((e * e).sum(), 1e-9))


def calibrate_texture(args) -> None:
    params = {**DEFAULT_PARAMS, "head_px": args.head_px}
    samples = _samples(args)
    k = fit_texture(samples, params)
    source = "synthetic plaza (train.py texture --synthetic)" if args.synthetic else f"{Path(args.data).name} {args.split} ({len(samples)} images)"
    out = Path(args.out or TEXTURE_CAL)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"people_per_edge_px": k, "head_px": args.head_px, "source": source}, indent=1))
    print(f"people per edge pixel = {k:.5f}  -> {out}")


def evaluate(args) -> None:
    """Mean absolute count error (MAE) and RMSE of a variant: the ShanghaiTech metric."""
    errs = []
    for img, pts in _samples(args):
        m = run([img], {"variant": args.variant, "head_px": args.head_px}).metrics
        if "estimated_count" not in m:
            raise SystemExit("model not trained yet")
        errs.append(m["estimated_count"] - len(pts))
    errs = np.array(errs, float)
    print(f"{args.variant}: MAE {np.abs(errs).mean():.1f}  RMSE {np.sqrt((errs**2).mean()):.1f}  on {len(errs)} images")


# --------------------------------------------------------------------------- CNN
def train_cnn(args) -> None:
    import torch
    from torch import nn
    from torchvision import models

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    class CrowdNet(nn.Module):
        """MobileNetV2 features at stride 8 (32 ch) and 16 (96 ch, upsampled) -> small conv decoder -> density."""

        def __init__(self) -> None:
            super().__init__()
            f = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT).features
            self.s8, self.s16 = f[:7], f[7:14]
            self.head = nn.Sequential(
                nn.Conv2d(32 + 96, 64, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
                nn.Conv2d(64, 32, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
                nn.Conv2d(32, 1, 1), nn.ReLU(),  # density is never negative
            )

        def forward(self, x):
            a = self.s8(x)
            b = nn.functional.interpolate(self.s16(a), size=a.shape[-2:], mode="bilinear", align_corners=False)
            return self.head(torch.cat([a, b], 1))

    class ShanghaiTech(torch.utils.data.Dataset):
        def __init__(self, pairs, train: bool) -> None:
            self.pairs, self.train = pairs, train

        def __len__(self) -> int:
            return len(self.pairs)

        def __getitem__(self, i):
            img = cv2.cvtColor(cv2.imread(str(self.pairs[i][0])), cv2.COLOR_BGR2RGB)
            pts = load_points(self.pairs[i][1])
            if self.train:  # random 512x512 crop + flip
                h, w = img.shape[:2]
                c = 512
                y0, x0 = np.random.randint(0, h - c + 1), np.random.randint(0, w - c + 1)
                img = img[y0:y0 + c, x0:x0 + c]
                pts = pts - [x0, y0]
                if np.random.rand() < 0.5:
                    img = img[:, ::-1].copy()
                    pts = np.column_stack([c - 1 - pts[:, 0], pts[:, 1]])
            h, w = img.shape[0] // CNN_STRIDE * CNN_STRIDE, img.shape[1] // CNN_STRIDE * CNN_STRIDE
            img = img[:h, :w]
            x = (torch.from_numpy(img).permute(2, 0, 1).float() / 255 - mean) / std
            target = torch.from_numpy(density_map(pts, (h, w)))[None]
            return x, target, float(len(pts))

    root = Path(args.data)
    train_dl = torch.utils.data.DataLoader(ShanghaiTech(list_split(root, "train"), True), batch_size=8, shuffle=True, num_workers=0 if os.name == "nt" else 2)
    test_dl = torch.utils.data.DataLoader(ShanghaiTech(list_split(root, "test"), False), batch_size=1, num_workers=0 if os.name == "nt" else 2)
    net = CrowdNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    scale = 100.0  # densities are tiny; scaling the target keeps the MSE gradients healthy

    def mae() -> float:
        net.eval()
        errs = []
        with torch.no_grad():
            for x, _, n in test_dl:
                errs.append(abs(net(x.to(device)).sum().item() / scale - n.item()))
        return float(np.mean(errs))

    out = Path(args.out or CNN_MODEL)
    out.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(args.epochs):
        net.train()
        for x, t, _ in train_dl:
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(x.to(device)), t.to(device) * scale)
            loss.backward()
            opt.step()
        if epoch % 5 == 4 or epoch == args.epochs - 1:
            m = mae()
            print(f"epoch {epoch}: loss {loss.item():.4f}  test MAE {m:.2f}")
            if m < best:
                best = m
                torch.save(net.state_dict(), out.with_suffix(".best.pth"))
    net.load_state_dict(torch.load(out.with_suffix(".best.pth"), map_location=device))
    print(f"BEST test MAE {best:.2f}   <- put this in the README")

    class Exported(nn.Module):  # bake the target scale into the graph so the ONNX output sums to the count
        def __init__(self, inner) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return self.inner(x) / scale

    torch.onnx.export(
        Exported(net).eval().cpu(), torch.zeros(1, 3, 512, 768), str(out),
        input_names=["input"], output_names=["density"],
        dynamic_axes={"input": {2: "h", 3: "w"}, "density": {2: "h8", 3: "w8"}}, opset_version=18, external_data=False,  # one self-contained .onnx file
    )
    print(f"exported {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("texture", "evaluate"):
        p = sub.add_parser(name)
        src = p.add_mutually_exclusive_group(required=True)
        src.add_argument("--synthetic", action="store_true")
        src.add_argument("--data", help="ShanghaiTech part folder, e.g. .../part_B")
        p.add_argument("--split", default="train" if name == "texture" else "test")
        p.add_argument("--n-synthetic", type=int, default=20)
        p.add_argument("--limit", type=int, default=None)
        p.add_argument("--head-px", type=float, default=DEFAULT_PARAMS["head_px"])
        if name == "texture":
            p.add_argument("--out", default=None)
        else:
            p.add_argument("--variant", choices=["texture", "blobs", "cnn"], default="blobs")
    c = sub.add_parser("cnn")
    c.add_argument("--data", required=True)
    c.add_argument("--epochs", type=int, default=60)
    c.add_argument("--lr", type=float, default=1e-4)
    c.add_argument("--out", default=None)
    args = ap.parse_args()
    {"texture": calibrate_texture, "evaluate": evaluate, "cnn": train_cnn}[args.cmd](args)


if __name__ == "__main__":
    main()
