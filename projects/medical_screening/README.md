# Medical Image Screening Classifier

> CSE381/CSE5635 Computer Vision portfolio · catalog #18 · Tier 3 · Advanced
> **Status: planned** · **[Live demo](https://cv237239.vercel.app/p/medical-screening)**

Screens medical images as normal or abnormal with honest precision/recall reporting and interpretability.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Recall at fixed precision, confusion matrix on the test split._

## How it works
transfer-learned CNN → class-imbalance handling → confusion matrix, precision/recall → occlusion map

**Input:** one chest X-ray or retinal photo
**Data:** Chest X-ray pneumonia or APTOS 2019 (Kaggle)

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on my test set |
|-----|-----------|--------------|-----------------------|
| `cnn` | CNN (baseline) | Frozen backbone + new head | _TODO_ |
| `weighted` | Class-weighted | Weighted loss + threshold tuned for recall | _TODO_ |
| `occlusion` | Occlusion map | Where the model looks | _TODO_ |

_TODO: 3–4 sentences comparing them: where each one wins, where it fails, and which you'd ship._

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/medical_screening/requirements.txt
python -m projects.medical_screening.main projects/medical_screening/samples/example.jpg --variant cnn
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
