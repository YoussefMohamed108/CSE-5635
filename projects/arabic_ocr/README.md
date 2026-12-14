# Arabic Handwritten Character Classifier

> CSE381/CSE5635 Computer Vision portfolio · catalog #14 · Tier 3 · Advanced
> **Status: planned** · **[Live demo](https://cv237239.vercel.app/p/arabic-ocr)**

Segments and classifies handwritten Arabic characters, comparing a classical baseline with a CNN.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Character accuracy: CNN vs HOG+SVM on the AHCD test set._

## How it works
binarise → connected components → HOG + SVM baseline → small CNN / transfer-learned classifier

**Input:** one photo or drawing of Arabic handwritten characters
**Data:** AHCD / Hijja (Kaggle) + self-written samples

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on my test set |
|-----|-----------|--------------|-----------------------|
| `hog_svm` | HOG + SVM (baseline) | Classical features | _TODO_ |
| `cnn` | CNN | Small CNN trained on AHCD | _TODO_ |
| `word` | Word reader | Segments a word into characters and reads them in order | _TODO_ |

_TODO: 3–4 sentences comparing them: where each one wins, where it fails, and which you'd ship._

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/arabic_ocr/requirements.txt
python -m projects.arabic_ocr.main projects/arabic_ocr/samples/example.jpg --variant hog_svm
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
