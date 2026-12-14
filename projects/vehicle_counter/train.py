"""Training for the vehicle crop classifier (the ``cnn`` variant).

Default data: the public **MIO-TCD classification** subset on Kaggle
(https://www.kaggle.com/datasets/yash88600/miotcd-dataset-50000-imagesclassification), 50,000 crops of
vehicles cut out of real traffic-surveillance cameras, the same kind of picture our MOG2 blobs give.
Its 11 classes are merged into the 5 this project uses (``CLASS_MAP``):

    motorbike  <- motorcycle
    car        <- car, pickup_truck
    van        <- work_van                     (the closest thing to a Cairo microbus)
    bus_truck  <- bus, single_unit_truck, articulated_truck      (shown as "bus/truck")
    other      <- background, pedestrian, bicycle, non-motorized_vehicle
                  (lets the CNN reject MOG2 blobs that are not motor vehicles; they are not counted)

Step 1, ``prepare``: find the class folders inside the Kaggle input, merge them, cap each class and
split 85/15 into train/ and valid/ (symlinks, nothing is copied):

    python -m projects.vehicle_counter.train prepare --src /kaggle/input --out /kaggle/working/vehicle_crops

Any dataset laid out as one folder per class works (e.g. "Vehicle Type Recognition" with Bus/Car/
motorcycle/Truck); folder names not in ``CLASS_MAP`` are skipped and listed.

Step 2, ``cnn`` (Kaggle GPU, notebooks/kaggle_vehicle_cnn.ipynb):

    python -m projects.vehicle_counter.train cnn --data /kaggle/working/vehicle_crops --epochs 12

which writes models/vehicle_cnn.onnx and models/vehicle_classes.json.
Export contract: input "input" float32 [N, 3, 96, 96] RGB ImageNet-normalised; output "logits" [N, C]
in the order of vehicle_classes.json.

Optional, own footage: ``crops`` cuts every moving blob out of a junction video so you can sort the
crops by hand into the same train/<class>/ and valid/<class>/ layout and fine-tune on your camera:

    python -m projects.vehicle_counter.train crops --video cairo1.mp4 --out data/vehicle_crops/unsorted --every 5
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from .core import CNN_MODEL, CNN_SIZE, DEFAULT_PARAMS, clean_mask, find_blobs, make_subtractor


# dataset folder name (lower case, spaces/hyphens -> "_") -> class used by this project
CLASS_MAP = {
    "motorcycle": "motorbike", "motorcycles": "motorbike", "motorbike": "motorbike", "motorbikes": "motorbike",
    "car": "car", "cars": "car", "pickup_truck": "car", "sedan": "car", "suv": "car", "taxi": "car",
    "work_van": "van", "van": "van", "minibus": "van", "microbus": "van",
    "bus": "bus_truck", "buses": "bus_truck", "truck": "bus_truck", "trucks": "bus_truck",
    "single_unit_truck": "bus_truck", "articulated_truck": "bus_truck", "heavy_truck": "bus_truck",
    "background": "other", "pedestrian": "other", "bicycle": "other", "non_motorized_vehicle": "other",
}
# ImageFolder classes are folder names, and "/" cannot be in one: rename for the app on export
DISPLAY_NAME = {"bus_truck": "bus/truck"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def _key(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def find_class_root(src: Path) -> list[Path]:
    """Every folder under ``src`` whose sub-folders are mostly known class names (e.g. train/, or the
    dataset root). Test folders without labels have no class sub-folders, so they are never picked."""
    roots = []
    for dirpath, dirnames, _ in os.walk(src, followlinks=True):
        known = [d for d in dirnames if _key(d) in CLASS_MAP]
        if len(known) >= 2 and len(known) >= len(dirnames) / 2:
            roots.append(Path(dirpath))
            dirnames[:] = []  # do not descend into the class folders themselves
    return roots


def _link_or_copy(src: Path, dst: Path) -> None:
    """Symlink (Linux/Kaggle); on Windows without symlink rights fall back to a hard link, then a copy."""
    try:
        dst.symlink_to(src)
    except OSError:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def prepare_dataset(src: Path, out: Path, per_class: int = 3000, valid_frac: float = 0.15, seed: int = 0) -> dict:
    """Merge the dataset's class folders into CLASS_MAP classes, cap, split, and symlink into out/."""
    roots = find_class_root(src)
    if not roots:
        raise SystemExit(f"no folder of class sub-folders found under {src}")
    files: dict[str, list[Path]] = {}
    skipped = set()
    for root in roots:
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            cls = CLASS_MAP.get(_key(d.name))
            if cls is None:
                skipped.add(d.name)
                continue
            files.setdefault(cls, []).extend(p for p in d.rglob("*") if p.suffix.lower() in IMAGE_EXT)
    rng = random.Random(seed)
    summary = {}
    for cls, paths in sorted(files.items()):
        paths = sorted(set(paths))
        rng.shuffle(paths)
        paths = paths[:per_class]  # MIO-TCD is ~50% cars: capping keeps training short and balanced
        n_valid = max(1, int(len(paths) * valid_frac))
        for split, part in (("valid", paths[:n_valid]), ("train", paths[n_valid:])):
            d = out / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for k, p in enumerate(part):
                link = d / f"{k:05d}{p.suffix.lower()}"
                if not link.exists():
                    _link_or_copy(p.resolve(), link)
        summary[cls] = {"train": len(paths) - n_valid, "valid": n_valid}
    print("class roots:", [str(r) for r in roots])
    if skipped:
        print("skipped folders (not in CLASS_MAP):", sorted(skipped))
    print("prepared:", summary)
    return summary


def extract_crops(video: str, out: Path, every: int = 5, warmup: int = 50, margin: float = 0.1) -> int:
    """Run MOG2 over the video and save each blob (with a margin) as a JPEG, every ``every`` frames."""
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video)
    sub = make_subtractor()
    n = saved = 0
    stem = Path(video).stem
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        mask = clean_mask(sub.apply(frame))
        if n <= warmup or n % every:
            continue
        H, W = frame.shape[:2]
        for k, b in enumerate(find_blobs(mask, DEFAULT_PARAMS)):
            x, y, w, h = b["box"]
            if x == 0 or y == 0 or x + w >= W or y + h >= H:
                continue  # skip vehicles cut by the frame edge
            mx, my = int(margin * w), int(margin * h)
            crop = frame[max(0, y - my):y + h + my, max(0, x - mx):x + w + mx]
            cv2.imwrite(str(out / f"{stem}_{n:06d}_{k}.jpg"), crop)
            saved += 1
    cap.release()
    return saved


def train_cnn(args: argparse.Namespace) -> None:
    import torch
    from torch import nn
    from torchvision import datasets, models, transforms

    device = "cuda" if torch.cuda.is_available() else "cpu"
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    # crops from a fixed camera vary in lighting and exact framing, not in viewpoint: augment those
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(CNN_SIZE, scale=(0.75, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.2),
        transforms.ToTensor(),
        norm,
    ])
    eval_tf = transforms.Compose([transforms.Resize((CNN_SIZE, CNN_SIZE)), transforms.ToTensor(), norm])
    root = Path(args.data)
    train_ds = datasets.ImageFolder(root / "train", train_tf)
    valid_ds = datasets.ImageFolder(root / "valid", eval_tf)
    classes = train_ds.classes
    print("classes:", classes, "train", len(train_ds), "valid", len(valid_ds))

    # balance the classes: buses and tuk-tuks are rarer than cars
    counts = np.bincount([t for _, t in train_ds.samples], minlength=len(classes))
    weights = torch.tensor(1.0 / np.maximum(counts, 1), dtype=torch.double)[[t for _, t in train_ds.samples]]
    sampler = torch.utils.data.WeightedRandomSampler(weights, len(train_ds))
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=args.batch, sampler=sampler, num_workers=4)
    valid_dl = torch.utils.data.DataLoader(valid_ds, batch_size=args.batch, num_workers=4)

    net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    net.classifier[3] = nn.Linear(net.classifier[3].in_features, len(classes))
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    def evaluate() -> tuple[float, np.ndarray]:
        net.eval()
        conf = np.zeros((len(classes), len(classes)), int)
        with torch.no_grad():
            for x, t in valid_dl:
                pred = net(x.to(device)).argmax(1).cpu().numpy()
                for a, b in zip(t.numpy(), pred):
                    conf[a, b] += 1
        return conf.trace() / max(conf.sum(), 1), conf

    out = Path(args.out or CNN_MODEL)
    out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(args.epochs):
        net.train()
        for x, t in train_dl:
            opt.zero_grad()
            loss = loss_fn(net(x.to(device)), t.to(device))
            loss.backward()
            opt.step()
        sched.step()
        acc, conf = evaluate()
        print(f"epoch {epoch}: loss {loss.item():.3f}  valid accuracy {acc:.3f}")
        if acc > best:
            best = acc
            torch.save(net.state_dict(), out.with_suffix(".best.pth"))

    net.load_state_dict(torch.load(out.with_suffix(".best.pth"), map_location=device))
    acc, conf = evaluate()
    print(f"BEST valid accuracy {acc:.3f}   <- put this in the README")
    print("confusion matrix (rows = truth, cols = prediction):", classes)
    print(conf)
    net.eval().cpu()
    torch.onnx.export(
        net, torch.zeros(1, 3, CNN_SIZE, CNN_SIZE), str(out),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=18, external_data=False,  # one self-contained .onnx file
    )
    out.with_name("vehicle_classes.json").write_text(json.dumps([DISPLAY_NAME.get(c, c) for c in classes]))
    print(f"exported {out} ({out.stat().st_size / 1e6:.1f} MB) and vehicle_classes.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="merge a public dataset's class folders into train/ and valid/")
    p.add_argument("--src", required=True, help="dataset root, e.g. /kaggle/input")
    p.add_argument("--out", required=True)
    p.add_argument("--per-class", type=int, default=3000, help="cap per merged class")
    c = sub.add_parser("crops", help="cut blob crops out of a video for hand labelling")
    c.add_argument("--video", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--every", type=int, default=5, help="use every Nth frame (avoid near-duplicates)")
    t = sub.add_parser("cnn", help="fine-tune MobileNetV3-Small on labelled crops and export ONNX")
    t.add_argument("--data", required=True, help="folder with train/<class>/ and valid/<class>/")
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare_dataset(Path(args.src), Path(args.out), args.per_class)
    elif args.cmd == "crops":
        print(f"saved {extract_crops(args.video, Path(args.out), args.every)} crops to {args.out}")
    else:
        train_cnn(args)


if __name__ == "__main__":
    main()
