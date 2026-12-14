"""Train the AHCD letter classifiers: the small CNN (exported to ONNX) and the HOG + linear SVM baseline.

Run on a GPU (``notebooks/train_kaggle.ipynb`` does exactly this):

    python -m projects.arabic_ocr.train --data /kaggle/input/ahcd1 --epochs 15

Data: AHCD (Arabic Handwritten Characters Dataset, El-Sawy et al. 2017) - 16,800 letters by 60 writers,
already split into 13,440 train / 3,360 test images as CSV files (one row = 32x32 = 1024 pixels).
Two quirks handled in ``load_split``: the images are stored transposed, and labels run 1..28.

Steps:
1. Load both splits and pass every image through ``core.normalize_glyph`` - the exact preprocessing
   the website applies to an uploaded photo, so training and inference see the same kind of input.
2. HOG + linear SVM baseline (scikit-learn LinearSVC); only W and b are saved (models/hog_svm_ahcd.npz).
3. Small CNN: two conv blocks (32 and 64 filters, BatchNorm, max-pool) + dropout + 2 dense layers,
   trained with light random affine augmentation (rotation/shift/shear = different handwriting).
4. Both are scored on the same official test split -> results.json and two confusion matrices.
5. CNN exported to ONNX (models/ahcd_cnn.onnx + ahcd_labels.json) for onnxruntime in ``core.py``.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from .core import LETTERS, hog_features, normalize_glyph


def _find(data: str, pattern: str) -> str:
    hits = glob.glob(str(Path(data) / "**" / pattern), recursive=True)
    if not hits:
        raise FileNotFoundError(f"no file matching {pattern} under {data}")
    return hits[0]


def load_split(data: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """(N, 32, 32) uint8 normalised glyphs and 0-based labels for split 'Train' or 'Test'."""
    raw = np.loadtxt(_find(data, f"csv{split}Images*.csv"), delimiter=",", dtype=np.float32)
    labels = np.loadtxt(_find(data, f"csv{split}Label*.csv"), delimiter=",", dtype=np.int64).ravel() - 1
    images = raw.reshape(-1, 32, 32).transpose(0, 2, 1)  # AHCD stores each image transposed
    images = np.clip(images, 0, 255).astype(np.uint8)
    return np.stack([normalize_glyph(im, ink_is_white=True) for im in images]), labels


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    cm = np.zeros((n, n), np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def save_confusion(cm: np.ndarray, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for _, n in LETTERS]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    import torch
    from sklearn.svm import LinearSVC
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from torchvision.transforms import v2

    ap = argparse.ArgumentParser(description="Train AHCD CNN + HOG/SVM baseline")
    ap.add_argument("--data", required=True, help="folder containing the AHCD csv files")
    ap.add_argument("--out", default=str(Path(__file__).with_name("models")))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n_cls = len(LETTERS)

    # --- 1. data --------------------------------------------------------------------------------
    x_tr, y_tr = load_split(args.data, "Train")
    x_te, y_te = load_split(args.data, "Test")
    print(f"train {len(y_tr)}  test {len(y_te)}")

    # --- 2. HOG + linear SVM --------------------------------------------------------------------
    svm = LinearSVC(C=0.5, max_iter=10000).fit(hog_features(x_tr), y_tr)
    svm_pred = svm.predict(hog_features(x_te))
    svm_acc = float((svm_pred == y_te).mean())
    np.savez_compressed(out / "hog_svm_ahcd.npz", W=svm.coef_.astype(np.float32), b=svm.intercept_.astype(np.float32))
    save_confusion(confusion(y_te, svm_pred, n_cls), out / "confusion_hog_svm.png", f"HOG+SVM test acc {svm_acc:.3f}")
    print(f"HOG+SVM test accuracy: {svm_acc:.4f}")

    # --- 3. CNN -----------------------------------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def block(cin: int, cout: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                             nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2))

    net = nn.Sequential(block(1, 32), block(32, 64), nn.Flatten(), nn.Dropout(0.4),
                        nn.Linear(64 * 8 * 8, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_cls)).to(device)
    augment = v2.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1), shear=8)
    to_t = lambda x: torch.from_numpy(x.astype(np.float32) / 255.0)[:, None]  # noqa: E731
    train_dl = DataLoader(TensorDataset(to_t(x_tr), torch.from_numpy(y_tr)), args.batch, shuffle=True)
    test_dl = DataLoader(TensorDataset(to_t(x_te), torch.from_numpy(y_te)), 512)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    def predict() -> np.ndarray:
        net.eval()
        with torch.no_grad():
            return torch.cat([net(x.to(device)).argmax(1).cpu() for x, _ in test_dl]).numpy()

    for epoch in range(args.epochs):
        net.train()
        for x, y in train_dl:
            x = augment(x.to(device))  # v2 draws one random warp per batch: cheap, still varies every step
            opt.zero_grad()
            loss = loss_fn(net(x), y.to(device))
            loss.backward()
            opt.step()
        sched.step()
        print(f"epoch {epoch + 1}/{args.epochs}  loss {loss.item():.3f}  test acc {(predict() == y_te).mean():.4f}")
    # (AHCD has no official validation split; we report the last epoch rather than picking the best test
    #  epoch, so the test number is not tuned on the test set.)

    cnn_pred = predict()
    cnn_acc = float((cnn_pred == y_te).mean())
    save_confusion(confusion(y_te, cnn_pred, n_cls), out / "confusion_cnn.png", f"CNN test acc {cnn_acc:.3f}")
    print(f"CNN test accuracy: {cnn_acc:.4f}")

    # --- 5. ONNX export -----------------------------------------------------------------------------
    net.eval().cpu()
    torch.onnx.export(net, torch.zeros(1, 1, 32, 32), str(out / "ahcd_cnn.onnx"), input_names=["glyph"],
                      output_names=["logits"], opset_version=18, external_data=False, dynamic_axes={"glyph": {0: "n"}, "logits": {0: "n"}})
    (out / "ahcd_labels.json").write_text(json.dumps({"classes": [n for _, n in LETTERS], "input_size": 32}, indent=1))
    (out / "results.json").write_text(json.dumps({
        "train": int(len(y_tr)), "test": int(len(y_te)), "epochs": args.epochs, "seed": args.seed,
        "hog_svm_test_accuracy": round(svm_acc, 4), "cnn_test_accuracy": round(cnn_acc, 4),
    }, indent=1))
    print(f"wrote models and results to {out}")


if __name__ == "__main__":
    main()
