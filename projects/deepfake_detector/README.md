# Deepfake Face-Frame Detector

> CSE381/CSE5635 Computer Vision portfolio · catalog #15 · Tier 3 · Advanced
> **Status: working (FFT baseline + trained CNN)** · **[Live demo](https://cv237239.vercel.app/p/deepfake-detector)**

Classifies whether the face in a video frame is real or manipulated, and shows where the evidence is.

| Real frame (p_fake 0.10) | Fake frame (p_fake 0.90) | Evidence map on the fake |
|---|---|---|
| ![real](../../web/public/samples/deepfake-detector/real.jpg) | ![fake](../../web/public/samples/deepfake-detector/fake.jpg) | ![evidence](../../web/public/samples/deepfake-detector/evidence.jpg) |

## Result
_Full training record for the model (data, network, hyper-parameters, results): [docs/MODELS.md](../../docs/MODELS.md#15-deepfake-face-frame-detector--efficientnet-b0)._

- **FFT baseline, synthetic proxy set:** validation accuracy 0.905, AUC 0.974 (200 held-out synthetic frames, `train.py fft --synthetic`).
- **On real data (140k Real and Fake Faces):** EfficientNet-B0 CNN **99.8% test accuracy, AUC 1.000** (best validation
  accuracy 99.8%; 3 epochs on 40,000 training faces, tested on all 20,000 test faces, trained locally on an RTX 5070 Ti in 9 minutes). The FFT baseline
  refit on 10,000 of these faces reaches only AUC 0.45 on validation: StyleGAN faces at 256×256 do not leave the
  spectral peaks it looks for, so the shipped FFT weights stay the synthetic fit. 99.8% says the CNN has learned this
  dataset's StyleGAN fingerprint; it is not evidence it would catch a different generator.

The synthetic numbers prove the pipeline works end to end; they are **not** a claim about real deepfakes.
The real comparison comes from the Kaggle notebook, which prints the test-set line to paste here.

## How it works (study guide)
1. **Find the face.** `find_face()` tries YuNet (`cv2.FaceDetectorYN`, if `models/face_detection_yunet.onnx` exists),
   then the largest skin-coloured blob (`cv2.cvtColor(..., COLOR_BGR2YCrCb)` + `cv2.inRange` on Cr 133–173, Cb 77–127,
   cleaned with `cv2.morphologyEx`), then a centred square. *Why YCrCb:* skin tones of every shade share a narrow
   chroma range once brightness (Y) is separated out.
2. **Frequency features.** `spectrum_features()` resizes the crop to 256×256 gray, takes `np.fft.fft2`, shifts DC to the
   centre, and converts to dB (`20·log10|F|`). It then averages over rings of equal radius (an *azimuthal average*), giving
   one number per frequency, pools them to 32 bins and subtracts the lowest band.
   *Intuition:* a camera image's spectrum falls off smoothly and ends in a floor of sensor noise. A generator up-samples
   from a coarse grid, which leaves bumps in the high-frequency tail, and a pasted face is smoother than the frame
   around it. Both change the shape of the tail of this 32-number curve.
3. **Logistic regression.** `fit_logreg()` in `train.py` standardises the 32 numbers and fits weights by gradient descent;
   `core.py` only does `sigmoid(w·x + b)`, so the baseline needs no ML library at run time.
4. **CNN.** `train.py cnn` fine-tunes an ImageNet EfficientNet-B0 with a new 2-way head, then `torch.onnx.export`s it.
   `core.py` runs it with `onnxruntime` (resize 224, RGB, ImageNet mean/std, softmax). Augmentations avoid blur and
   resizing on purpose: they would wipe out the very artefacts the network should learn.
5. **Occlusion map.** `occlusion_map()` slides a mean-grey patch (1/8 of the face) over the crop and re-scores every
   position. Where covering a region pushes the score away from the verdict, that region carried the evidence;
   the heat is shown with `cv2.applyColorMap(..., COLORMAP_JET)` blended over the face.

## Variations and how they differ
Pick a variation with `--variant` on the CLI or the **Variation** dropdown on the website.

| Key | Variation | What changes | Result |
|-----|-----------|--------------|--------|
| `fft` | Frequency baseline | 32-number azimuthal spectrum + logistic regression; no deep model | AUC 0.974 on synthetic proxy frames; 140k faces: AUC 0.45 (no signal) |
| `cnn` | CNN | Transfer-learned EfficientNet-B0 on the face crop, exported to ONNX | **99.8% test accuracy, AUC 1.000** on the 140k-faces test split |
| `occlusion` | Evidence map | Same decision, plus where it comes from: grey-patch occlusion, scored by the CNN if present, else by the FFT model | Correctly lights up the region a scorer depends on (unit test) |

**Discussion.** The FFT baseline is tiny, explainable and fast (one FFT per frame), and it looks at exactly the
artefact we can name: energy in the high-frequency tail. Its weakness is that the same tail is changed by things that
have nothing to do with manipulation: heavy JPEG, motion blur or a resized upload can make a real frame look "too
smooth", so it is brittle across sources. The CNN learns its own features from 100k faces and is expected to win clearly
on the same distribution, but it is a black box and can latch onto dataset quirks (for example FFHQ's alignment)
rather than manipulation. The occlusion variant does not change the decision; it makes either model auditable, which
is what a newsroom or a moderator actually needs: it shows whether the score came from the face itself or from a
corner of the background. I would ship the CNN with the occlusion map on, and keep the FFT score as a cheap second
opinion that flags frames where the two disagree.

## Data
- **Training (Kaggle):** "140k Real and Fake Faces" (real = FFHQ, NVIDIA, CC BY-NC-SA 4.0; fake = StyleGAN). Non-commercial
  academic use; images are never committed. Check the terms on the dataset page before downloading.
- Datasets with stricter terms (FaceForensics++, Celeb-DF, DFDC) need a signed request form; they were not used.
- **Shipped weights / tests / demo:** `synthetic.py` draws cartoon faces with the same two frequency fingerprints, so no
  real person's face is in the repo.

## How to run
```bash
git clone https://github.com/YoussefMohamed108/CSE-5635
cd CSE-5635
pip install -r projects/deepfake_detector/requirements.txt
python -m projects.deepfake_detector.main projects/deepfake_detector/samples/fake_frame.jpg --variant occlusion
python -m projects.deepfake_detector.train fft --synthetic        # refit the shipped baseline (≈1 min)
```
Train the CNN with [`notebooks/kaggle_deepfake_cnn.ipynb`](notebooks/kaggle_deepfake_cnn.ipynb) (instructions inside),
then drop `deepfake_cnn.onnx` into [`models/`](models/README.md). Tests: `pytest projects/deepfake_detector`.

## What I learned
A 99.8% test accuracy mostly shows that the CNN learned one dataset's StyleGAN fingerprint, not that it can catch any deepfake. The occlusion map was the most useful variation, because it shows whether a decision came from the face or from the background.

## Built with
Python · OpenCV · NumPy · ONNX Runtime · PyTorch (training only) — CSE381 Computer Vision, MSA University
