"""Train the chest X-ray screeners (plain and class-weighted MobileNetV2) and export both to ONNX.

Run on a GPU (``notebooks/train_kaggle.ipynb`` does exactly this):

    python -m projects.medical_screening.train --data /kaggle/input/chest-xray-pneumonia/chest_xray --epochs 6

Data: "Chest X-Ray Images (Pneumonia)" (Kermany et al. 2018, Kaggle: paultimothymooney/chest-xray-pneumonia),
folders train/ and test/, each with NORMAL/ and PNEUMONIA/. The official val/ folder has only 16 images,
so we hold out a stratified 10% of train/ as validation instead.

Steps:
1. Same preprocessing as ``model.py`` (224x224 RGB, ImageNet mean/std) plus light augmentation.
2. ``cnn``: MobileNetV2 (ImageNet weights) with the backbone frozen and a new 2-class head, plain
   cross-entropy, threshold 0.5. With ~3 pneumonia images per normal one it learns to favour "pneumonia".
3. ``weighted``: same network, cross-entropy weighted by inverse class frequency, then the decision
   threshold is chosen on validation as the highest one that still reaches >= 95% recall.
4. Both models and the classical opacity score are evaluated on the official test split: confusion
   matrix, precision, recall (sensitivity), specificity, F1 and ROC AUC -> results.json + PNGs.
5. ONNX export: models/xray_cnn{,_weighted}.onnx + .json (classes, input size, threshold).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

CLASSES = ["NORMAL", "PNEUMONIA"]


def screening_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import roc_auc_score

    pred = (p >= threshold).astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    tn, fn = int(((pred == 0) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"threshold": round(threshold, 3), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": round((tp + tn) / len(y), 4), "precision": round(prec, 4), "recall": round(rec, 4),
            "specificity": round(tn / max(tn + fp, 1), 4), "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
            "auc": round(float(roc_auc_score(y, p)), 4)}


def threshold_for_recall(y: np.ndarray, p: np.ndarray, target: float = 0.95) -> float:
    """Highest threshold whose recall on (y, p) is still >= target."""
    for t in np.sort(np.unique(p))[::-1]:
        if ((p >= t) & (y == 1)).sum() / max((y == 1).sum(), 1) >= target:
            return float(t)
    return 0.0


def save_confusion(m: dict, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Reds")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], CLASSES)
    ax.set_yticks([0, 1], CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{title}\nrecall {m['recall']:.3f}  precision {m['precision']:.3f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    import cv2
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, models, transforms

    from .core import opacity_score

    ap = argparse.ArgumentParser(description="Train chest X-ray screeners")
    ap.add_argument("--data", required=True, help="folder with train/ and test/ (each NORMAL/, PNEUMONIA/)")
    ap.add_argument("--out", default=str(Path(__file__).with_name("models")))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--recall", type=float, default=0.95, help="recall target for the weighted threshold")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- 1. data ----------------------------------------------------------------------------------
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([transforms.Grayscale(3), transforms.Resize((240, 240)), transforms.RandomCrop(224),
                                   transforms.RandomRotation(7), transforms.ColorJitter(0.15, 0.15),
                                   transforms.ToTensor(), norm])
    eval_tf = transforms.Compose([transforms.Grayscale(3), transforms.Resize((224, 224)), transforms.ToTensor(), norm])
    root = Path(args.data)
    full = datasets.ImageFolder(root / "train")
    assert full.classes == CLASSES, full.classes
    rng = random.Random(args.seed)
    idx = {c: [i for i, (_, y) in enumerate(full.samples) if y == c] for c in (0, 1)}
    val_idx = [i for c in (0, 1) for i in rng.sample(idx[c], len(idx[c]) // 10)]
    tr_idx = sorted(set(range(len(full))) - set(val_idx))
    train_ds = Subset(datasets.ImageFolder(root / "train", train_tf), tr_idx)
    val_ds = Subset(datasets.ImageFolder(root / "train", eval_tf), val_idx)
    test_ds = datasets.ImageFolder(root / "test", eval_tf)
    y_val = np.array([full.samples[i][1] for i in val_idx])
    y_test = np.array([y for _, y in test_ds.samples])
    counts = np.bincount([full.samples[i][1] for i in tr_idx], minlength=2)
    print(f"train {len(tr_idx)} (normal {counts[0]}, pneumonia {counts[1]})  val {len(val_idx)}  test {len(y_test)}")

    def probs(net, ds) -> np.ndarray:
        net.eval()
        with torch.no_grad():
            return torch.cat([net(x.to(device)).softmax(1)[:, 1].cpu() for x, _ in DataLoader(ds, 64)]).numpy()

    def train(weighted: bool):
        torch.manual_seed(args.seed)
        net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        for p in net.parameters():
            p.requires_grad = False
        net.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(net.last_channel, 2))  # the only trainable layer
        net.to(device)
        w = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32) if weighted else None
        loss_fn = nn.CrossEntropyLoss(weight=w.to(device) if w is not None else None)
        opt = torch.optim.Adam(net.classifier.parameters(), 1e-3)
        dl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=2)
        for epoch in range(args.epochs):
            net.train()
            for x, y in dl:
                opt.zero_grad()
                loss = loss_fn(net(x.to(device)), y.to(device))
                loss.backward()
                opt.step()
            print(f"{'weighted' if weighted else 'plain'} epoch {epoch + 1}/{args.epochs} loss {loss.item():.3f}")
        return net

    results = {}
    for kind, weighted in (("cnn", False), ("weighted", True)):
        net = train(weighted)
        p_val, p_test = probs(net, val_ds), probs(net, test_ds)
        thr = threshold_for_recall(y_val, p_val, args.recall) if weighted else 0.5
        results[kind] = screening_metrics(y_test, p_test, thr)
        save_confusion(results[kind], out / f"confusion_{kind}.png", f"{kind} (test)")
        print(kind, results[kind])
        net.eval().cpu()
        stem = "xray_cnn" if kind == "cnn" else "xray_cnn_weighted"
        torch.onnx.export(net, torch.zeros(1, 3, 224, 224), str(out / f"{stem}.onnx"), input_names=["image"],
                          output_names=["logits"], opset_version=18, external_data=False,
                          dynamic_axes={"image": {0: "n"}, "logits": {0: "n"}})
        (out / f"{stem}.json").write_text(json.dumps({"classes": CLASSES, "input_size": 224, "threshold": thr}, indent=1))
        net.to(device)

    # classical stand-in on the same test split, for the README comparison
    p_cls = np.array([opacity_score(cv2.imread(path))[0] for path, _ in test_ds.samples])
    results["classical_opacity"] = screening_metrics(y_test, p_cls, 0.5)
    print("classical", results["classical_opacity"])
    results["data"] = {"train": len(tr_idx), "val": len(val_idx), "test": int(len(y_test)), "epochs": args.epochs}
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print(f"wrote models and results to {out}")


if __name__ == "__main__":
    main()
