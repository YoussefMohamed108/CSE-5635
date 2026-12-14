"""Training for the vehicle crop classifier (the ``cnn`` variant).

Step 1, on your PC: cut every moving blob out of your own junction videos, ready to sort by hand.

    python -m projects.vehicle_counter.train crops --video cairo1.mp4 --out data/vehicle_crops/unsorted --every 5

    Then drag the crops into one folder per class, e.g.
        data/vehicle_crops/train/{car,microbus,bus,truck,motorbike,tuktuk}/  (≈80% of them)
        data/vehicle_crops/valid/{same classes}/                               (≈20%)
    A few hundred crops are enough for transfer learning. Zip the folder and upload it to Kaggle as a
    private dataset (images of public roads; keep it private if plates or faces are readable).

Step 2, on Kaggle (GPU): notebooks/kaggle_vehicle_cnn.ipynb runs

    python -m projects.vehicle_counter.train cnn --data /kaggle/input/<your-dataset> --epochs 15

which writes models/vehicle_cnn.onnx and models/vehicle_classes.json.
Export contract: input "input" float32 [N, 3, 96, 96] RGB ImageNet-normalised; output "logits" [N, C]
in the order of vehicle_classes.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .core import CNN_MODEL, CNN_SIZE, DEFAULT_PARAMS, clean_mask, find_blobs, make_subtractor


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
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=args.batch, sampler=sampler, num_workers=2)
    valid_dl = torch.utils.data.DataLoader(valid_ds, batch_size=args.batch, num_workers=2)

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
    out.with_name("vehicle_classes.json").write_text(json.dumps(classes))
    print(f"exported {out} ({out.stat().st_size / 1e6:.1f} MB) and vehicle_classes.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crops", help="cut blob crops out of a video for hand labelling")
    c.add_argument("--video", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--every", type=int, default=5, help="use every Nth frame (avoid near-duplicates)")
    t = sub.add_parser("cnn", help="fine-tune MobileNetV3-Small on labelled crops and export ONNX")
    t.add_argument("--data", required=True, help="folder with train/<class>/ and valid/<class>/")
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.cmd == "crops":
        print(f"saved {extract_crops(args.video, Path(args.out), args.every)} crops to {args.out}")
    else:
        train_cnn(args)


if __name__ == "__main__":
    main()
