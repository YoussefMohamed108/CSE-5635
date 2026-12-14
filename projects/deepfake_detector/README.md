# Deepfake Face-Frame Detector

> CSE381/CSE5635 Computer Vision portfolio · catalog #15 · Tier 3 · Advanced
> **Status: planned** · **[Live demo](https://cv237239.vercel.app/p/deepfake-detector)**

Classifies whether a face in a frame is real or manipulated, and shows where the evidence is.

![demo](samples/demo.gif)

## Result
_TODO: one line with the key metric. Target: Frame-level AUC / accuracy: CNN vs frequency baseline._

## How it works
face detection + crop → frequency-domain baseline → transfer-learned CNN → occlusion map

**Input:** one video frame containing a face
**Data:** Public deepfake dataset subset (check licence terms first)

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result on my test set |
|-----|-----------|--------------|-----------------------|
| `fft` | Frequency baseline | FFT spectrum features + logistic regression | _TODO_ |
| `cnn` | CNN | Transfer-learned real/fake classifier | _TODO_ |
| `occlusion` | Evidence map | Occlusion map over the face | _TODO_ |

_TODO: 3–4 sentences comparing them: where each one wins, where it fails, and which you'd ship._

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/deepfake_detector/requirements.txt
python -m projects.deepfake_detector.main projects/deepfake_detector/samples/example.jpg --variant fft
```

## What I learned
_TODO: two-sentence reflection._

## Built with
Python · OpenCV · NumPy — CSE381 Computer Vision, MSA University
