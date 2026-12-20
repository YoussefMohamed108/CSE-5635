# Arabic Handwritten Character Classifier

> CSE381/CSE5635 Computer Vision portfolio · catalog #14 · Tier 3 · Advanced
> **Status: working (AHCD-trained HOG + SVM and CNN, word reader)** · **[Live demo](https://cv237239.vercel.app/p/arabic-ocr)**

Reads handwritten Arabic letters, and whole words written letter by letter, comparing a classical HOG + SVM
pipeline with a small CNN trained on AHCD.

![demo](samples/demo.gif)

## Result
_Full training record for the model (data, network, hyper-parameters, results): [docs/MODELS.md](../../docs/MODELS.md#14-arabic-handwritten-character-classifier--small-cnn)._

**CNN 94.5% vs HOG + SVM 83.6% character accuracy on the 3,360-image AHCD test set** (13,440 training letters,
15 epochs; AHCD has no separate validation split, so the script reports the last epoch instead of picking the best
test epoch). Numbers in [`models/results.json`](models/results.json); confusion matrices in `models/confusion_cnn.png`
and `confusion_hog_svm.png`. The website now uses the AHCD-trained SVM instead of the font bootstrap.

What runs today, from a clean clone: the HOG + SVM bootstrap (trained on 2,688 augmented printed-font letters)
reads the bundled sample letters and the sample word "كتب" correctly (see `tests/`). Printed fonts are not
handwriting, so expect much lower accuracy on your own handwriting until `train.py` has replaced it with the
AHCD-trained SVM.

## How it works (study guide)

### Step 1 – Binarise: `binarize`
Grayscale → Gaussian blur → **Otsu** threshold (`cv2.threshold(..., THRESH_OTSU)`). The border pixels decide the
polarity: if the border is white, the paper is white, so the image is inverted. The result is always **white ink
on black**, the AHCD convention, whether you upload a photo of a notebook or an AHCD image.

### Step 2 – Normalise each glyph to 32×32: `normalize_glyph`
Crop the bounding box of **all** ink, pad to a square (keeping the aspect ratio, so ا stays thin), add a ~10%
margin and `cv2.resize(..., INTER_AREA)` to 32×32. Cropping all ink matters: ب ت ث differ *only* in their dots, so
a crop of the main stroke would make them identical.

### Step 3a – Baseline: HOG + linear SVM (`hog`, `classify_hog_svm`)
* `hog` is written out in NumPy (OpenCV 5 no longer ships `HOGDescriptor`): Sobel gradients → unsigned angle →
  each **8×8 cell** votes magnitudes into **9 orientation bins** → overlapping **2×2-cell blocks** are
  L2-Hys normalised → 3·3·4·9 = **324 numbers**. Intuition: it describes *which way the strokes run* in each
  region, and is insensitive to pen pressure and ink colour.
* A **linear SVM** (one-vs-rest) gives each class a weight vector; the prediction is `argmax(W·hog + b)`.
  Only W (28×324) and b are stored, so inference is one matrix multiply in NumPy.

### Step 3b – CNN (`train.py`, `model.py`)
Two conv blocks (32 then 64 filters, BatchNorm, ReLU, max-pool) → dropout → 128 → 28. Trained 15 epochs on the
13,440 AHCD training letters with random rotation/shift/shear (= different writers), exported to **ONNX**.
The CNN learns its own stroke detectors instead of fixed gradient histograms, and pooling makes it tolerant to
small shifts.

### Step 3c – Word reader (`segment_letters`)
1. **Connected components** (`cv2.connectedComponentsWithStats`) give letter bodies, dots and hamzas.
2. Components shorter than 40% of the tallest are **dots**; each joins the body it overlaps most horizontally.
3. A body wider than 1.4× its height is a run of **joined letters**: it is cut in the middle of each run of
   columns whose ink is thinner than ~1.5 stroke widths (the baseline that connects Arabic letters). The stroke
   width comes from the distance transform (`cv2.distanceTransform`).
4. Letters are sorted by their **right edge, descending**, because Arabic is read right-to-left, and each one is
   classified with the CNN (or HOG + SVM before training).

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result |
|-----|-----------|--------------|--------|
| `hog_svm` | HOG + SVM (baseline) | Fixed gradient-orientation features + linear SVM | 99.8% held-out on augmented fonts; AHCD: 83.6% test |
| `cnn` | CNN | Learned convolutional features, trained on AHCD handwriting | **94.5% test** on AHCD (3,360 letters, 15 epochs) |
| `word` | Word reader | Adds segmentation + right-to-left ordering in front of the classifier | Reads the sample word كتب (3/3 letters) |

**Discussion.** HOG + SVM is fast, tiny (~50 KB) and easy to reason about: you can draw the HOG cells and see what
it compares. But its 8×8 cells are coarse, so letters that differ by a small loop or a dot position (ع/غ, ف/ق,
ح/خ) land in almost the same descriptor. The CNN learns finer, position-tolerant features and is usually 10–15
points better on AHCD. The cost is training on a GPU and a model that is harder to explain. The word reader is the
variation closest to a real product, and most of its errors come from **segmentation** rather than
classification: joined handwriting has ligatures where the "thin joint" rule cuts in the wrong place, and letters
such as س can be split into several pieces. It works well for letters written separately (as children do in the
Hijja dataset) and is a starting point for connected script. I would ship the CNN as the classifier behind the word
reader.

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/arabic_ocr/requirements.txt
python -m projects.arabic_ocr.main projects/arabic_ocr/samples/word_sample.png --variant word
pytest projects/arabic_ocr
```
Photograph a letter on white paper, crop it roughly and pass it with `--variant hog_svm` or `--variant cnn`.

### Train the CNN and the AHCD SVM (Kaggle, free GPU)
1. Upload `notebooks/train_kaggle.ipynb` to Kaggle, turn on **GPU** and **Internet**, add the dataset
   **Arabic Handwritten Characters Dataset** (`mloey1/ahcd1`).
2. Run all (≈ 5 min). Download `models.zip`, unzip into `projects/arabic_ocr/models/` and commit
   `ahcd_cnn.onnx`, `ahcd_labels.json`, `hog_svm_ahcd.npz`, `results.json` and the confusion matrices.
   `core.py` picks the AHCD SVM up automatically instead of the font bootstrap.

`samples/make_bank.py` rebuilds the font bootstrap (needs Pillow + scikit-learn from `requirements-train.txt`).

## What I learned
HOG with an SVM is small and explainable but too coarse for Arabic letters that differ only by a dot or a small loop, and the CNN closed most of that gap (83.6% to 94.5%). For whole words, segmentation turned out to be the weak link rather than classification.

## Built with
Python · OpenCV · NumPy · scikit-learn and PyTorch (training only) · ONNX Runtime — CSE381 Computer Vision, MSA University
