"""Train the MobileNetV2 leaf-disease classifier and export it to ONNX (plus the kNN baseline bank).

Run on a GPU (Kaggle notebook `notebooks/train_kaggle.ipynb` does exactly this):

    python -m projects.leaf_disease_classifier.train --data /kaggle/input/plantvillage-dataset/color \
        --epochs 5 --out projects/leaf_disease_classifier/models

What it does, step by step:
1. Loads an ImageFolder dataset (one sub-folder per class, PlantVillage layout) and makes a stratified
   80/10/10 train/val/test split with a fixed seed, so every number in the README is reproducible.
2. Transfer learning: ImageNet MobileNetV2, backbone frozen, a new Dropout + Linear head for our classes.
   Only the head trains, which is fast and avoids overfitting a 54k-image dataset of near-duplicates.
3. Evaluates on the test split: accuracy + confusion matrix (results.json, confusion_matrix.png).
4. Exports the model to ONNX (leaf_mobilenetv2.onnx + leaf_labels.json) for ``core.py``/onnxruntime,
   so the website never needs PyTorch.
5. Builds the kNN baseline bank (knn_bank.npz) from the same train split with ``core.extract_features``
   and scores it on the same test split, so the CNN-vs-kNN comparison is apples to apples.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def stratified_split(samples: list[tuple[str, int]], seed: int = 42, val: float = 0.1, test: float = 0.1):
    by_class: dict[int, list[int]] = defaultdict(list)
    for i, (_, y) in enumerate(samples):
        by_class[y].append(i)
    rng = random.Random(seed)
    tr, va, te = [], [], []
    for idx in by_class.values():
        rng.shuffle(idx)
        n_te, n_va = int(len(idx) * test), int(len(idx) * val)
        te += idx[:n_te]
        va += idx[n_te:n_te + n_va]
        tr += idx[n_te + n_va:]
    return tr, va, te


def save_confusion(cm: np.ndarray, classes: list[str], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(6, len(classes) * 0.35), max(5, len(classes) * 0.35)))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=6)
    ax.set_yticks(range(len(classes)), classes, fontsize=6)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, models, transforms

    from .core import extract_features, knn_predict

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="ImageFolder root (one folder per class)")
    ap.add_argument("--out", default=str(Path(__file__).with_name("models")))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--knn-per-class", type=int, default=60, help="training images per class kept in the kNN bank")
    ap.add_argument("--knn-test", type=int, default=1000, help="test images used to score the kNN baseline")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- 1. data -----------------------------------------------------------------------------
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # same as model.py
    train_tf = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(),
                                   transforms.ColorJitter(0.2, 0.2, 0.1), transforms.ToTensor(), norm])
    eval_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), norm])
    base = datasets.ImageFolder(args.data)
    classes = base.classes
    tr, va, te = stratified_split(base.samples, args.seed)
    train_ds = Subset(datasets.ImageFolder(args.data, train_tf), tr)
    eval_ds = datasets.ImageFolder(args.data, eval_tf)
    loaders = {
        "train": DataLoader(train_ds, args.batch, shuffle=True, num_workers=2),
        "val": DataLoader(Subset(eval_ds, va), args.batch, num_workers=2),
        "test": DataLoader(Subset(eval_ds, te), args.batch, num_workers=2),
    }
    print(f"{len(classes)} classes | train {len(tr)} val {len(va)} test {len(te)} | device {device}")

    # --- 2. model: frozen MobileNetV2 + new head ------------------------------------------------
    net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    for p in net.features.parameters():
        p.requires_grad = False
    net.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(net.last_channel, len(classes)))
    net.to(device)
    opt = torch.optim.Adam(net.classifier.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    def evaluate(loader) -> tuple[float, np.ndarray]:
        net.eval()
        cm = np.zeros((len(classes), len(classes)), np.int64)
        with torch.no_grad():
            for x, y in loader:
                pred = net(x.to(device)).argmax(1).cpu().numpy()
                for t, p in zip(y.numpy(), pred):
                    cm[t, p] += 1
        return float(np.trace(cm) / cm.sum()), cm

    best, best_state = -1.0, None
    for epoch in range(args.epochs):
        net.train()
        for x, y in loaders["train"]:
            opt.zero_grad()
            loss = loss_fn(net(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
        acc, _ = evaluate(loaders["val"])
        print(f"epoch {epoch + 1}/{args.epochs}  loss {loss.item():.3f}  val acc {acc:.4f}")
        if acc > best:
            best, best_state = acc, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)

    # --- 3. test --------------------------------------------------------------------------------
    cnn_acc, cnn_cm = evaluate(loaders["test"])
    save_confusion(cnn_cm, classes, out / "confusion_cnn.png", f"MobileNetV2 test acc {cnn_acc:.3f}")
    print(f"MobileNetV2 test accuracy: {cnn_acc:.4f}")

    # --- 4. ONNX export ---------------------------------------------------------------------------
    net.eval().cpu()
    torch.onnx.export(net, torch.randn(1, 3, 224, 224), str(out / "leaf_mobilenetv2.onnx"),
                      input_names=["image"], output_names=["logits"], opset_version=18, external_data=False,
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    (out / "leaf_labels.json").write_text(json.dumps({"classes": classes, "input_size": 224}, indent=1))

    # --- 5. kNN baseline bank + score on the same test split -----------------------------------
    rng = random.Random(args.seed)
    per_class: dict[int, list[int]] = defaultdict(list)
    for i in tr:
        per_class[base.samples[i][1]].append(i)
    feats, labels = [], []
    for y, idx in per_class.items():
        for i in rng.sample(idx, min(args.knn_per_class, len(idx))):
            feats.append(extract_features(cv2.imread(base.samples[i][0])))
            labels.append(y)
    bank = (np.stack(feats), np.array(labels), classes, "PlantVillage")
    np.savez_compressed(out / "knn_bank.npz", features=bank[0], labels=bank[1], classes=np.array(classes))
    test_idx = rng.sample(te, min(args.knn_test, len(te)))
    knn_cm = np.zeros_like(cnn_cm)
    for i in test_idx:
        path, y = base.samples[i]
        pred, _, _ = knn_predict(extract_features(cv2.imread(path)), 5, bank)
        knn_cm[y, classes.index(pred)] += 1
    knn_acc = float(np.trace(knn_cm) / knn_cm.sum())
    save_confusion(knn_cm, classes, out / "confusion_knn.png", f"kNN baseline test acc {knn_acc:.3f}")
    print(f"kNN baseline test accuracy: {knn_acc:.4f} (on {len(test_idx)} test images)")

    (out / "results.json").write_text(json.dumps({
        "classes": len(classes), "train": len(tr), "val": len(va), "test": len(te),
        "cnn_test_accuracy": round(cnn_acc, 4), "knn_test_accuracy": round(knn_acc, 4),
        "knn_test_images": len(test_idx), "epochs": args.epochs, "seed": args.seed,
    }, indent=1))
    print(f"wrote model, labels, kNN bank and results to {out}")


if __name__ == "__main__":
    main()
