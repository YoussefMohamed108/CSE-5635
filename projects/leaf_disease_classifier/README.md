# Crop Leaf-Disease Classifier

> CSE381/CSE5635 Computer Vision portfolio · catalog #13 · Tier 3 · Advanced
> **Status: working (classical baseline, trained CNN, severity)** · **[Live demo](https://cv237239.vercel.app/p/leaf-disease-classifier)**

Diagnoses common crop leaf diseases from a phone photo, comparing a classical colour/texture baseline
with a transfer-learned CNN, and measures how much of the leaf is affected.

![demo](samples/demo.gif)

## Result
_Full training record for the model (data, network, hyper-parameters, results): [docs/MODELS.md](../../docs/MODELS.md#13-crop-leaf-disease-classifier--mobilenetv2)._

**MobileNetV2 96.9% vs kNN baseline 55.3% test accuracy on 38 PlantVillage classes** (colour images,
stratified 80/10/10 split, seed 42: 43,471 train / 5,417 val / 5,417 test). Best validation accuracy 96.7% after
5 epochs with a frozen backbone (trained locally on an RTX 5070 Ti in 6 minutes). Numbers in
[`models/results.json`](models/results.json); confusion matrices in `models/confusion_cnn.png` and `confusion_knn.png`.

![CNN confusion matrix](models/confusion_cnn.png)

What runs today, from a clean clone: on the procedural sample leaves (5 conditions, unseen seeds) the kNN
baseline gets ≥ 85% right (see `tests/`), and the severity variation reports 0% for a healthy leaf and
2–16% for the diseased ones.

## How it works (study guide)

### Step 1 – Find the leaf: `segment_leaf`
| What | OpenCV call | Why |
|---|---|---|
| Convert to HSV, take the **saturation** channel | `cv2.cvtColor(..., COLOR_BGR2HSV)` | A leaf (green, yellow or brown) is colourful; PlantVillage backgrounds are grey/white, i.e. low saturation. Saturation separates them better than brightness, which changes with lighting. |
| Blur + **Otsu** threshold | `cv2.GaussianBlur`, `cv2.threshold(..., THRESH_OTSU)` | Otsu picks the threshold automatically by splitting the histogram into two classes with minimum within-class variance, so it adapts to every photo. |
| Opening, keep the **largest contour**, draw it filled | `cv2.morphologyEx(MORPH_OPEN)`, `cv2.findContours`, `cv2.drawContours(..., -1)` | Opening removes specks; filling the outer contour also fills holes, so white mildew spots (low saturation) still count as leaf. |

### Step 2 – Describe the leaf with 36 numbers: `extract_features`
* **Hue histogram (18 bins)** inside the leaf mask – healthy leaves pile up in the green bins, blight in the brown/orange bins, chlorosis in yellow.
* **8 statistics** – mean/std of saturation and value, and the fractions of lesion, yellow, white and dark pixels.
* **LBP texture histogram (10 bins)** – each pixel compares itself with its 8 neighbours to make an 8-bit code; "uniform" codes (≤ 2 transitions) describe edges/spots/flat areas. Powdery mildew and spots change texture even when the colour barely changes.

### Step 3a – Baseline: distance-weighted kNN (`knn_predict`)
Features are **z-scored** (each dimension divided by its spread, otherwise the large histogram values would dominate),
then the k = 5 nearest reference leaves vote, each with weight 1/distance. The reference bank is
`models/knn_bank.npz` (60 real PlantVillage leaves per class, written by `train.py`) or, before training,
12 procedural leaves per condition from `samples/make_sample.py`.

### Step 3b – CNN: MobileNetV2 transfer learning (`train.py`, `model.py`)
1. ImageNet MobileNetV2, **backbone frozen**, new `Dropout + Linear` head for our classes: only ~50k weights learn, so 5 epochs on a free Kaggle GPU are enough.
2. Exported to **ONNX** and run with `onnxruntime` – the website needs no PyTorch.
3. `model.py` applies the same 224×224 resize and ImageNet mean/std as training. Getting this wrong is the #1 cause of "great in the notebook, wrong on the website".

### Step 3c – Severity (`lesion_masks`, `severity_grade`)
Inside the leaf mask every pixel is classified by hue: green band (33–90) = healthy, yellow band (18–33) = chlorosis,
anything else (brown, black, white) = lesion. `% affected = (lesion + yellow pixels) / leaf pixels`, mapped to a
0–4 grade (< 1%, < 5%, < 15%, < 30%, ≥ 30%), similar to field disease-severity scales.

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result |
|-----|-----------|--------------|--------|
| `knn` | Colour/texture kNN (baseline) | Hand-crafted colour + LBP features, distance-weighted kNN | ≥ 85% on procedural leaves; PlantVillage: 55.3% test (1,000 images) |
| `cnn` | MobileNetV2 | Learned features, frozen ImageNet backbone + new head, ONNX | **96.9% test** (best val 96.7%, 5 epochs) on 38 PlantVillage classes |
| `severity` | Lesion severity | No classifier: segments lesions/yellowing and reports % affected + grade | 0% healthy, 2–16% diseased samples |

**Discussion.** The kNN baseline only sees what I told it to measure (colour proportions and texture), so it
separates diseases with distinct colours (yellowing vs. brown blight vs. white mildew) but struggles between
diseases that look alike in colour, such as different bacterial and fungal spot diseases on the same crop. It also
needs no GPU and its mistakes are explainable from the features. The CNN learns shape cues (spot borders, concentric
rings, vein patterns) that the hand-crafted features cannot express, which is why transfer learning usually wins by
a wide margin on PlantVillage. Its weakness is that PlantVillage photos all have the same plain background, so it can
fail on field photos with soil and other leaves behind them. The severity variation answers a different question
("how bad is it?" instead of "what is it?"), and a farmer often needs that to decide whether to spray. Its hue rules
break under strong yellow lighting or on naturally variegated leaves. I would ship the CNN for the diagnosis with
severity next to it, and keep kNN as the fallback that works offline.

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/leaf_disease_classifier/requirements.txt
python -m projects.leaf_disease_classifier.main projects/leaf_disease_classifier/samples/leaf_blight.jpg --variant severity
python -m projects.leaf_disease_classifier.samples.make_sample   # regenerate the procedural sample leaves
pytest projects/leaf_disease_classifier
```

### Train the CNN (Kaggle, free GPU)
1. Upload `notebooks/train_kaggle.ipynb` to Kaggle, turn on **GPU** and **Internet**, add the dataset
   **PlantVillage** (`abdallahalidev/plantvillage-dataset`).
2. Run all. It clones this repo and runs `train.py` (≈ 15 min on a T4).
3. Download `models.zip`, unzip into `projects/leaf_disease_classifier/models/`, commit
   `leaf_mobilenetv2.onnx`, `leaf_labels.json`, `knn_bank.npz`, `results.json` and the confusion matrices.

On your own GPU instead: `pip install -r projects/leaf_disease_classifier/requirements-train.txt` and
`python -m projects.leaf_disease_classifier.train --data <PlantVillage>/color`.

## What I learned
Transfer learning took the accuracy from 55.3% with hand-crafted colour and texture features to 96.9%, because the CNN learns shape cues such as spot borders and rings that my features could not express. PlantVillage's plain backgrounds make the number optimistic, so a field photo with soil behind the leaf is the real test.

## Built with
Python · OpenCV · NumPy · PyTorch (training only) · ONNX Runtime — CSE381 Computer Vision, MSA University
