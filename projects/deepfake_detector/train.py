"""Training for the Deepfake Face-Frame Detector.

Two models, two commands (run from the repository root):

    # 1) FFT baseline: logistic regression on 32 spectrum numbers. Runs on a laptop in seconds.
    python -m projects.deepfake_detector.train fft --synthetic          # reproduce the shipped weights
    python -m projects.deepfake_detector.train fft --data DIR           # refit on a real dataset

    # 2) CNN: transfer-learned EfficientNet-B0 (or ResNet-18 / MobileNetV3), exported to ONNX. Needs a GPU (Kaggle).
    python -m projects.deepfake_detector.train cnn --data DIR --epochs 3 --arch efficientnet_b0

DIR layout (this is how the Kaggle "140k Real and Fake Faces" dataset is already arranged):
    DIR/train/real/*.jpg  DIR/train/fake/*.jpg  DIR/valid/real/...  DIR/valid/fake/...  [DIR/test/...]

Both commands write into projects/deepfake_detector/models/, which core.py reads at run time.
The CNN export contract: input "input" float32 [N, 3, 224, 224] RGB, ImageNet-normalised;
output "logits" float32 [N, 2] in the order [real, fake].
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from .core import CNN_MODEL, CNN_SIZE, FFT_WEIGHTS, crop, find_face, spectrum_features

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# --------------------------------------------------------------------------- shared metrics
def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUC = probability that a random fake scores higher than a random real (rank formula)."""
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# --------------------------------------------------------------------------- FFT + logistic regression
def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, lr: float = 0.5, steps: int = 3000) -> dict:
    """Plain batch gradient descent on the logistic loss with standardised features (no sklearn needed)."""
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-6
    Z = (X - mean) / std
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = p - y
        w -= lr * (Z.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return {"mean": mean.tolist(), "std": std.tolist(), "w": w.tolist(), "b": float(b)}


def predict_logreg(model: dict, X: np.ndarray) -> np.ndarray:
    Z = (X - np.array(model["mean"])) / np.array(model["std"])
    return 1 / (1 + np.exp(-(Z @ np.array(model["w"]) + model["b"])))


def _list_split(root: Path, split: str, limit: int | None) -> tuple[list[Path], np.ndarray]:
    paths, labels = [], []
    for label, cls in ((0, "real"), (1, "fake")):
        files = sorted(p for p in (root / split / cls).glob("*") if p.suffix.lower() in IMG_EXT)[:limit]
        paths += files
        labels += [label] * len(files)
    return paths, np.array(labels, np.float32)


def _features(paths: list[Path], detect_faces: bool) -> np.ndarray:
    feats = []
    for p in paths:
        img = cv2.imread(str(p))
        if detect_faces:
            img = crop(img, find_face(img)[0])
        feats.append(spectrum_features(img))
    return np.array(feats)


def train_fft(args: argparse.Namespace) -> None:
    if args.synthetic:
        from .synthetic import dataset

        imgs, y = dataset(args.n_synthetic, seed=0)
        # same path as inference: find the face, crop it, then take the spectrum
        X = np.array([spectrum_features(crop(i, find_face(i)[0])) for i in imgs])
        vimgs, vy = dataset(args.n_synthetic // 4, seed=1)
        vX = np.array([spectrum_features(crop(i, find_face(i)[0])) for i in vimgs])
        source = f"synthetic proxy ({2 * args.n_synthetic} images, train.py fft --synthetic)"
    else:
        root = Path(args.data)
        tp, y = _list_split(root, "train", args.limit)
        vp, vy = _list_split(root, "valid", args.limit and args.limit // 4)
        print(f"train {len(tp)} images, valid {len(vp)} images")
        X, vX = _features(tp, args.detect_faces), _features(vp, args.detect_faces)
        source = f"{root.name} ({len(tp)} training images)"

    model = fit_logreg(X, y)
    p = predict_logreg(model, vX)
    acc, auc = float(((p >= 0.5) == vy).mean()), roc_auc(vy, p)
    model.update(source=source, val_accuracy=round(acc, 4), val_auc=round(auc, 4))
    out = Path(args.out or FFT_WEIGHTS)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, indent=1))
    print(f"validation accuracy {acc:.3f}  AUC {auc:.3f}  -> {out}")


# --------------------------------------------------------------------------- CNN (PyTorch -> ONNX)
def train_cnn(args: argparse.Namespace) -> None:
    import torch
    from torch import nn
    from torchvision import datasets, models, transforms

    device = "cuda" if torch.cuda.is_available() else "cpu"
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((CNN_SIZE, CNN_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.1),  # no blur/resize augmentations: they erase the evidence
        transforms.ToTensor(),
        norm,
    ])
    eval_tf = transforms.Compose([transforms.Resize((CNN_SIZE, CNN_SIZE)), transforms.ToTensor(), norm])

    root = Path(args.data)

    def load(split: str, tf):
        ds = datasets.ImageFolder(root / split, tf)
        # ImageFolder sorts classes alphabetically (fake=0, real=1); remap so that fake is class 1.
        fake_idx = ds.class_to_idx["fake"]
        ds.target_transform = lambda t: int(t == fake_idx)
        if args.limit:
            idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[: args.limit]
            ds = torch.utils.data.Subset(ds, idx.tolist())
        return torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=split == "train", num_workers=0 if os.name == "nt" else 2)

    train_dl, valid_dl = load("train", train_tf), load("valid", eval_tf)

    # ImageNet-pretrained backbone, new 2-way head; every layer is fine-tuned (low learning rate)
    if args.arch == "resnet18":  # ~45 MB ONNX
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        net.fc = nn.Linear(net.fc.in_features, 2)
    elif args.arch == "efficientnet_b0":  # ~16 MB ONNX
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, 2)
    else:  # mobilenet_v3_small, ~6 MB ONNX, fastest on the CPU backend
        net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        net.classifier[3] = nn.Linear(net.classifier[3].in_features, 2)
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(train_dl))
    loss_fn = nn.CrossEntropyLoss()

    def evaluate(dl) -> tuple[float, float]:
        net.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x, t in dl:
                ps.append(torch.softmax(net(x.to(device)), 1)[:, 1].cpu().numpy())
                ys.append(t.numpy())
        y, p = np.concatenate(ys), np.concatenate(ps)
        return float(((p >= 0.5) == y).mean()), roc_auc(y, p)

    best = -1.0
    out = Path(args.out or CNN_MODEL)
    out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        net.train()
        for i, (x, t) in enumerate(train_dl):
            opt.zero_grad()
            loss = loss_fn(net(x.to(device)), t.to(device))
            loss.backward()
            opt.step()
            sched.step()
            if i % 200 == 0:
                print(f"epoch {epoch} step {i}/{len(train_dl)} loss {loss.item():.4f}")
        acc, auc = evaluate(valid_dl)
        print(f"epoch {epoch}: valid accuracy {acc:.4f}  AUC {auc:.4f}")
        if auc > best:
            best = auc
            torch.save(net.state_dict(), out.with_suffix(".best.pth"))

    net.load_state_dict(torch.load(out.with_suffix(".best.pth"), map_location=device))
    if (root / "test").exists():
        acc, auc = evaluate(load("test", eval_tf))
        print(f"TEST accuracy {acc:.4f}  AUC {auc:.4f}   <- put this line in the README")
    net.eval().cpu()
    torch.onnx.export(
        net, torch.zeros(1, 3, CNN_SIZE, CNN_SIZE), str(out),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=18, external_data=False,  # one self-contained .onnx file
    )
    print(f"exported {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="model", required=True)

    f = sub.add_parser("fft", help="fit the FFT logistic regression")
    src = f.add_mutually_exclusive_group(required=True)
    src.add_argument("--synthetic", action="store_true", help="fit on synthetic.py images (no dataset needed)")
    src.add_argument("--data", help="dataset root with train/ and valid/ folders")
    f.add_argument("--n-synthetic", type=int, default=400, help="synthetic frames per class")
    f.add_argument("--detect-faces", action="store_true", help="crop faces first (for full frames, not face crops)")
    f.add_argument("--limit", type=int, default=None, help="max images per class per split")
    f.add_argument("--out", default=None)

    c = sub.add_parser("cnn", help="fine-tune a CNN and export ONNX")
    c.add_argument("--data", required=True)
    c.add_argument("--arch", choices=["efficientnet_b0", "resnet18", "mobilenet_v3_small"], default="efficientnet_b0")
    c.add_argument("--epochs", type=int, default=3)
    c.add_argument("--batch", type=int, default=64)
    c.add_argument("--lr", type=float, default=3e-4)
    c.add_argument("--limit", type=int, default=None, help="subsample each split (quick runs)")
    c.add_argument("--out", default=None)

    args = ap.parse_args()
    (train_fft if args.model == "fft" else train_cnn)(args)


if __name__ == "__main__":
    main()
