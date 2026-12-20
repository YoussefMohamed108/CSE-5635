# Medical Image Screening Classifier (chest X-ray)

> CSE381/CSE5635 Computer Vision portfolio · catalog #18 · Tier 3 · Advanced
> **Status: working (trained plain and class-weighted CNNs)** · **[Live demo](https://cv237239.vercel.app/p/medical-screening)**

Screens a frontal chest X-ray as NORMAL or PNEUMONIA, reports precision and recall honestly, and shows
where the model looked.

> **Educational project only.** Not a medical device, not validated, never to be used for diagnosis.

![demo](samples/demo.gif)

## Result
_Full training record for the model (data, network, hyper-parameters, results): [docs/MODELS.md](../../docs/MODELS.md#18-medical-image-screening--mobilenetv2-plain-and-class-weighted)._

**Recall 0.979 at precision 0.830 (class-weighted, threshold 0.595, accuracy 86.2%) vs recall 0.995 /
precision 0.768 (plain CNN, accuracy 80.9%) on the 624-image test split.** Specificity rises from 0.50 to 0.67, so the
weighted model sends a third fewer healthy patients for review while missing 8 of 390 pneumonia films instead of 2.
AUC 0.948 vs 0.952; the classical opacity score reaches AUC 0.27. Training used 4,695 images with a stratified 521-image
validation hold-out (6 epochs each, trained locally on an RTX 5070 Ti). Numbers in
[`models/results.json`](models/results.json).

![weighted confusion matrix](models/confusion_weighted.png)

What runs today, from a clean clone: on procedural X-rays the classical opacity score separates normal from
consolidated lungs (tests), and the occlusion map's hottest cell lands on the drawn consolidation.

## How it works (study guide)

### Step 1 – Transfer-learned CNN (`train.py`, `model.py`)
* **Data:** Kaggle "Chest X-Ray Images (Pneumonia)", 5,216 training films (1,341 normal, 3,875 pneumonia), 624 test.
  The official validation folder has 16 images, so 10% of train is held out (stratified) instead.
* **Model:** MobileNetV2 with ImageNet weights, every layer **frozen**, a new 2-class `Dropout + Linear` head (~9 MB as ONNX, small enough for git). X-rays are
  grayscale, so they are repeated to 3 channels and normalised with ImageNet mean/std (same code path in `model.py`).
* **Export:** ONNX, run with `onnxruntime`. Each model ships with a JSON holding its decision **threshold**.

### Step 2 – Class imbalance (the `weighted` variation)
With 3 pneumonia films per normal one, plain cross-entropy learns "say pneumonia when unsure". The weighted model
multiplies each class's loss by `N / (2 · N_class)`, so both classes count equally. Then the threshold is chosen on
the validation split as **the highest threshold that still gives ≥ 95% recall**: in screening, a missed sick
patient (false negative) costs more than an extra radiologist look (false positive).

### Step 3 – Honest metrics (`screening_metrics` in `train.py`)
Accuracy hides imbalance (always saying "pneumonia" already scores 62% on the test split), so the README reports
the confusion matrix, **recall** (sensitivity: TP / (TP + FN)), **precision** (TP / (TP + FP)), specificity and ROC AUC.

### Step 4 – Occlusion map (`occlusion_map`)
Cover one region with a grey patch (median colour), re-score, record `drop = P(original) − P(occluded)`. Repeat on
an 8×8 grid (patches 2 cells wide, so neighbours overlap), upsample with `cv2.resize(INTER_CUBIC)` and colour with
`cv2.applyColorMap(COLORMAP_JET)`. Red = covering this region lowered the score the most = the model relied on it.
It needs only the model's output, so it works on any black box. If the hot spot falls on the text markers or the
shoulder instead of the lungs, the model has learned a shortcut.

### Fallback – classical lung-opacity score (`lung_fields`, `opacity_score`)
Until the ONNX files exist every variant uses this, and says so:
1. **CLAHE** (`cv2.createCLAHE`) evens out exposure between films.
2. **Otsu** (inverted) marks dark = air. Dark regions touching the border are air *outside* the body; the two
   largest remaining ones are the lungs.
3. The **convex hull** of each lung (`cv2.convexHull`) is the lung *field*. A consolidation turns part of the lung
   bright, so it drops out of the dark mask but is still inside the hull.
4. `opaque %` = hull pixels closer to soft-tissue than to air brightness (after an opening that removes thin ribs).
   A logistic curve maps ~6% opaque to P = 0.5.

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on the test split |
|-----|-----------|--------------|--------------------------|
| `cnn` | CNN (baseline) | Plain cross-entropy, threshold 0.5 | Recall 0.995, precision 0.768, specificity 0.50, AUC 0.948 |
| `weighted` | Class-weighted | Balanced loss + threshold tuned for ≥ 95% recall on validation | Recall 0.979, precision 0.830, specificity 0.67, AUC 0.952 (threshold 0.595) |
| `occlusion` | Occlusion map | Same model, plus a sensitivity map of where it looks | Not measured quantitatively; on procedural X-rays the hottest cell lands on the drawn consolidation (see tests) |

**Discussion.** The plain CNN looks good on accuracy, but much of that comes from the imbalance: it rarely says
"normal", so specificity is low and many healthy patients would be recalled. The class-weighted model with a
recall-targeted threshold makes the trade-off explicit: we choose the operating point (≥ 95% recall) and then report
the precision we pay for it, which is how a screening test is evaluated in practice. Its threshold comes from
validation, never from the test set. The occlusion map changes no prediction, but it is the variation that builds
(or destroys) trust: it is the quickest way to catch a model that has learned hospital-specific markers instead of
lung opacity. It costs 65 forward passes per image. I would ship the weighted model with the occlusion map
shown next to every positive result.

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/medical_screening/requirements.txt
python -m projects.medical_screening.main projects/medical_screening/samples/xray_pneumonia.jpg --variant occlusion
pytest projects/medical_screening
```

### Train the CNNs (Kaggle, free GPU)
1. Upload `notebooks/train_kaggle.ipynb` to Kaggle, turn on **GPU** and **Internet**, add the dataset
   **Chest X-Ray Images (Pneumonia)** (`paultimothymooney/chest-xray-pneumonia`).
2. Run all (≈ 15 min). Download `models.zip`, unzip into `projects/medical_screening/models/` and commit
   `xray_cnn.onnx`, `xray_cnn.json`, `xray_cnn_weighted.onnx`, `xray_cnn_weighted.json`, `results.json` and the
   confusion matrices.

## What I learned
In screening, accuracy is the wrong headline number; choosing the operating point for recall and reporting the precision paid for it is what matters. Class weighting with a validation-picked threshold cut false alarms by a third while still catching 98% of pneumonia cases.

## Built with
Python · OpenCV · NumPy · PyTorch and scikit-learn (training only) · ONNX Runtime — CSE381 Computer Vision, MSA University
