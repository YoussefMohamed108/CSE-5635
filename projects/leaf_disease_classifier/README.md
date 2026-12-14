# Crop Leaf-Disease Classifier

> CSE381/CSE5635 Computer Vision portfolio · catalog #13 · Tier 3 · Advanced
> **Status: planned** · **[Live demo](https://cv237239.vercel.app/p/leaf-disease-classifier)**

Diagnoses common crop leaf diseases from a phone photo, comparing a classical baseline with a transfer-learned CNN.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Test accuracy: CNN vs kNN baseline (e.g. 96.1% vs 71.4%), plus confusion matrix._

## How it works
classical colour/texture features + kNN baseline → MobileNetV2 frozen backbone + new head → export to ONNX

**Input:** one phone photo of a crop leaf
**Data:** PlantVillage (Kaggle) + some self-captured local leaves

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on my test set |
|-----|-----------|--------------|-----------------------|
| `knn` | Colour/texture kNN (baseline) | Hand-crafted features + kNN | _TODO_ |
| `cnn` | MobileNetV2 | Transfer-learned CNN | _TODO_ |
| `severity` | Lesion severity | Segments lesions and reports % of leaf affected | _TODO_ |

_TODO: 3–4 sentences comparing them: where each one wins, where it fails, and which you'd ship._

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/leaf_disease_classifier/requirements.txt
python -m projects.leaf_disease_classifier.main projects/leaf_disease_classifier/samples/example.jpg --variant knn
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
