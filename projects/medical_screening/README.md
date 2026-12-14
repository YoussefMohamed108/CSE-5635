# Medical Image Screening Classifier (chest X-ray)

> CSE381/CSE5635 Computer Vision portfolio · catalog #18 · Tier 3 · Advanced
> **Status: working with a classical stand-in; CNNs waiting for Kaggle training** · **[Live demo](https://cv237239.vercel.app/p/medical-screening)**

Screens a frontal chest X-ray as NORMAL or PNEUMONIA, reports precision and recall honestly, and shows
where the model looked.

> **Educational project only.** Not a medical device, not validated, never to be used for diagnosis.

![demo](samples/demo.gif)

## Result
_TODO after running the Kaggle notebook: from `models/results.json`, e.g. "Recall 0.97 at precision 0.83
(class-weighted, threshold 0.31) vs recall 0.99 / precision 0.75 (plain CNN) on the 624-image test split",
and add `models/confusion_weighted.png`._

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
| `cnn` | CNN (baseline) | Plain cross-entropy, threshold 0.5 | _TODO: recall / precision / AUC_ |
| `weighted` | Class-weighted | Balanced loss + threshold tuned for ≥ 95% recall on validation | _TODO_ (classical fallback: threshold 0.35 instead of 0.5) |
| `occlusion` | Occlusion map | Same model, plus a sensitivity map of where it looks | _TODO: does the hot spot fall in the lungs on most test films?_ |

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
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy · PyTorch and scikit-learn (training only) · ONNX Runtime — CSE381 Computer Vision, MSA University
