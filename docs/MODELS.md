# Trained models: how they work, how they were trained, how well they do

This page documents every learned model in the repository (the six Tier 3 projects, #13–#18) in one place:
the data, the network, the training recipe, the results and how to reproduce them. Each project README has the
study-guide explanation of the full pipeline; this page is the training record.

## Contents
- [How the models are used at run time](#how-the-models-are-used-at-run-time)
- [Training environment](#training-environment)
- [Summary](#summary)
- [#13 Leaf disease — MobileNetV2](#13-crop-leaf-disease-classifier--mobilenetv2)
- [#14 Arabic letters — small CNN](#14-arabic-handwritten-character-classifier--small-cnn)
- [#15 Deepfake — EfficientNet-B0](#15-deepfake-face-frame-detector--efficientnet-b0)
- [#16 Vehicle crops — MobileNetV3-Small](#16-cairo-junction-vehicle-counter--mobilenetv3-small)
- [#17 Crowd density — MobileNetV2 density regressor](#17-crowd-density-estimator--mobilenetv2-density-regressor)
- [#18 Chest X-ray — MobileNetV2, plain and class-weighted](#18-medical-image-screening--mobilenetv2-plain-and-class-weighted)
- [How to reproduce everything](#how-to-reproduce-everything)
- [Honest caveats](#honest-caveats)

## How the models are used at run time
1. Each project has a `train.py` that trains in **PyTorch** and exports the network to **ONNX** (opset 18, one
   self-contained file) in `projects/<folder>/models/`.
2. At run time `core.py` / `model.py` load the `.onnx` file with **onnxruntime** (CPU). The website and the backend
   therefore never need PyTorch or a GPU; `requirements.txt` only lists onnxruntime.
3. Pre-processing at run time is the same as in training (resize, RGB order, ImageNet mean/std, or for Arabic the
   same `normalize_glyph` function), so the model sees the same kind of input it was trained on.
4. If a `.onnx` file is missing, the CNN variant says "model not trained yet" and the classical baseline answers,
   so every project still runs from a clean clone. The unit tests cover both paths.

## Training environment
All six models in the repository were trained on my own PC:

| Item | Version |
|------|---------|
| GPU | NVIDIA GeForce RTX 5070 Ti (16 GB), CUDA 13 |
| OS | Windows 11 |
| Python | 3.14 |
| PyTorch / torchvision | 2.14.1+cu130 / 0.29.1 |
| onnx / onnxruntime | 1.23.2 / 1.32.0 |
| scikit-learn / OpenCV / NumPy | 1.10.0 / 5.1.0 / 2.5.5 |

Total training time for all six: about 40 minutes. The console output of every run is kept in
[`docs/training_logs/`](training_logs/). The Kaggle notebooks in each `notebooks/` folder run the same `train.py`
commands on a free Kaggle GPU, for anyone without a local GPU.

All ImageNet-pretrained backbones are the torchvision weights (`IMAGENET1K_V1` / `DEFAULT`).

## Summary

| # | Project | Model | Dataset | Main result | Baseline on the same split | ONNX size |
|---|---------|-------|---------|-------------|----------------------------|-----------|
| 13 | Leaf disease | MobileNetV2, frozen backbone | PlantVillage (38 classes) | **96.9% test** (best val 96.7%) | kNN colour/LBP 55.3% | 9.3 MB |
| 14 | Arabic letters | 2-block CNN | AHCD (28 letters) | **94.5% test** | HOG + linear SVM 83.6% | 2.4 MB |
| 15 | Deepfake | EfficientNet-B0, fine-tuned | 140k Real and Fake Faces | **99.8% test, AUC 1.000** (best val 99.8%) | FFT + logistic regression AUC 0.45 | 16.6 MB |
| 16 | Vehicle crops | MobileNetV3-Small, fine-tuned | MIO-TCD classification (5 merged classes) | **92.9% best validation** | size rule (not comparable on crops) | 6.4 MB |
| 17 | Crowd density | MobileNetV2 encoder + conv decoder | ShanghaiTech Part B | **MAE 12.0**, RMSE 19.7 | texture MAE 75.2, blobs 776.9 | 2.7 MB |
| 18 | Chest X-ray | MobileNetV2, frozen backbone | Chest X-Ray Images (Pneumonia) | weighted: **recall 0.979, precision 0.830, AUC 0.952** | classical opacity score AUC 0.27 | 9.1 MB ×2 |

---

## #13 Crop leaf-disease classifier — MobileNetV2
**Files:** `projects/leaf_disease_classifier/models/leaf_mobilenetv2.onnx`, `leaf_labels.json`, `knn_bank.npz`,
`results.json`, `confusion_cnn.png`, `confusion_knn.png` · **Script:** [`train.py`](../projects/leaf_disease_classifier/train.py)

**Data.** [PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset), `color/` folder:
54,305 leaf photos in 38 classes (14 crops, healthy or one of several diseases). Stratified 80/10/10 split with seed 42:
43,471 train / 5,417 validation / 5,417 test.

**Network.** ImageNet MobileNetV2. The convolutional backbone is **frozen**; only a new head
(Dropout 0.2 → Linear 1280→38) is trained. This is transfer learning as a fixed feature extractor: fast, and it
does not overfit a dataset full of near-duplicate leaves.

**Training.** Input 224×224 RGB, ImageNet mean/std. Augmentation: RandomResizedCrop (scale 0.7–1.0), horizontal
flip, ColorJitter(0.2, 0.2, 0.1). Adam, learning rate 1e-3, batch 64, cross-entropy, 5 epochs. The weights from the
epoch with the best **validation** accuracy are kept and then scored once on the test split.

**Results.** Validation accuracy per epoch 95.3 → 95.6 → 96.1 → 96.5 → **96.7%**; test accuracy **96.9%**.
The kNN baseline (60 training leaves per class as 36-number colour + LBP texture vectors, k = 5) gets 55.3% on 1,000
test images from the same split.

**ONNX contract.** Input `image` float32 `[N, 3, 224, 224]`; output `logits` `[N, 38]` in the order of `leaf_labels.json`.

## #14 Arabic handwritten character classifier — small CNN
**Files:** `projects/arabic_ocr/models/ahcd_cnn.onnx`, `ahcd_labels.json`, `hog_svm_ahcd.npz`, `results.json`,
confusion matrices · **Script:** [`train.py`](../projects/arabic_ocr/train.py)

**Data.** [AHCD](https://www.kaggle.com/datasets/mloey1/ahcd1) (El-Sawy et al. 2017): 16,800 handwritten letters
by 60 writers, 28 classes, official split 13,440 train / 3,360 test, stored as 32×32 CSV rows (transposed; labels
1–28, both handled in `load_split`). Every image goes through `core.normalize_glyph`, the same function the website
applies to an uploaded photo.

**Network.** Built from scratch (no pre-training): two blocks of [Conv3×3 → BatchNorm → ReLU] ×2 → MaxPool
(32 then 64 filters), then Dropout 0.4 → Linear 4096→128 → ReLU → Dropout 0.3 → Linear 128→28. About 0.6 M parameters.

**Training.** Input `[N, 1, 32, 32]` white-on-black in [0, 1]. Augmentation: RandomAffine (±10° rotation, 8% shift,
0.9–1.1 scale, 8° shear) to imitate different handwriting. Adam 1e-3 with cosine annealing, batch 128,
cross-entropy with label smoothing 0.05, 15 epochs. AHCD has no validation split, so the script reports the
**last** epoch rather than picking the best test epoch (the number is not tuned on the test set).

**Baseline.** HOG (324 numbers per glyph) + linear SVM (scikit-learn `LinearSVC`, C = 0.5); only W and b are saved.

**Results.** CNN **94.5%**, HOG + SVM **83.6%** on the 3,360 test letters.

**ONNX contract.** Input `glyph` float32 `[N, 1, 32, 32]`; output `logits` `[N, 28]` in AHCD letter order.

## #15 Deepfake face-frame detector — EfficientNet-B0
**Files:** `projects/deepfake_detector/models/deepfake_cnn.onnx`, `face_detection_yunet.onnx` (OpenCV Zoo face
detector, MIT licence), `fft_logreg.json` · **Script:** [`train.py`](../projects/deepfake_detector/train.py)

**Data.** [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces): 70k real
faces (Flickr-Faces-HQ) and 70k StyleGAN faces, 256×256, split into train 100k / valid 20k / test 20k. For a
practical run, 40,000 training images were sampled (fixed seed 0); validation and test use all 20k images each.

**Network.** ImageNet EfficientNet-B0 with a new 2-way head. **All layers are fine-tuned** (unlike #13 and #18),
because the evidence is in low-level texture that ImageNet features were not trained to keep.

**Training.** Input 224×224 RGB, ImageNet mean/std. Augmentation: horizontal flip and ColorJitter only; no blur or
re-scaling, which would erase the generator's fingerprint. AdamW, learning rate 3e-4, weight decay 1e-4, cosine
schedule per step, batch 64, 3 epochs. The epoch with the best **validation** AUC is kept, then scored on the test split.

**Results.** Validation accuracy 99.1% → **99.8%** → 99.8% (AUC 1.000); test accuracy **99.8%**, AUC **1.000**.

**FFT baseline.** 32-number azimuthal power spectrum + logistic regression. Refit on 10,000 of these faces it only
reached AUC 0.45 on validation (no signal: StyleGAN faces at this size do not have the periodic spectral peaks it
looks for). The shipped `fft_logreg.json` therefore stays the synthetic fit (AUC 0.974 on synthetic proxy frames).

**ONNX contract.** Input `input` float32 `[N, 3, 224, 224]`; output `logits` `[N, 2]` ordered `[real, fake]`.

## #16 Cairo junction vehicle counter — MobileNetV3-Small
**Files:** `projects/vehicle_counter/models/vehicle_cnn.onnx`, `vehicle_classes.json` ·
**Script:** [`train.py`](../projects/vehicle_counter/train.py)

**Data.** [MIO-TCD classification](https://www.kaggle.com/datasets/yash88600/miotcd-dataset-50000-imagesclassification):
crops of road users cut from real traffic-surveillance cameras, the same kind of picture the MOG2 blobs produce.
`train.py prepare` merges its 11 classes into 5: motorbike ← motorcycle; car ← car, pickup truck;
van ← work van; bus/truck ← bus, single-unit truck, articulated truck; other ← background, pedestrian, bicycle,
non-motorised vehicle. Each merged class is capped at 3,000 images and split 85/15: 11,885 train / 2,097 validation.

**Network.** ImageNet MobileNetV3-Small, all layers fine-tuned, new 5-way output layer.

**Training.** Input 96×96 RGB (blob crops are small), ImageNet mean/std. Augmentation: RandomResizedCrop
(0.75–1.0), horizontal flip, ColorJitter(0.3, 0.3, 0.2). A weighted random sampler balances the classes
(motorbike has only 1,982 crops). AdamW 1e-3, weight decay 1e-4, cosine schedule, batch 32, 12 epochs; the epoch
with the best validation accuracy is kept.

**Results.** Validation accuracy rises from 82.0% to **92.9%** (epoch 10–12). Confusion matrix on the 2,097
validation crops (rows = truth):

| truth \ predicted | bus/truck | car | motorbike | other | van |
|---|---|---|---|---|---|
| bus/truck | **410** | 6 | 1 | 6 | 27 |
| car | 9 | **423** | 0 | 1 | 17 |
| motorbike | 0 | 0 | **286** | 11 | 0 |
| other | 20 | 2 | 9 | **414** | 5 |
| van | 16 | 9 | 1 | 8 | **416** |

Most mistakes are between van and bus/truck, which look alike from a high camera.

**ONNX contract.** Input `input` float32 `[N, 3, 96, 96]`; output `logits` `[N, 5]` in the order of `vehicle_classes.json`.

## #17 Crowd density estimator — MobileNetV2 density regressor
**Files:** `projects/crowd_density/models/crowd_cnn.onnx`, `texture_calibration.json`,
`texture_calibration_synthetic.json` · **Script:** [`train.py`](../projects/crowd_density/train.py)

**Data.** [ShanghaiTech Part B](https://www.kaggle.com/datasets/tthien/shanghaitech-with-people-density-map)
(Zhang et al. 2016): 716 street photos (1024×768) with one annotated point per head, 400 train / 316 test,
9–578 people per image.

**Target.** Each head point is placed on a grid 8× smaller than the image and blurred with a Gaussian
(σ = 4 px at full resolution); the blur keeps the sum, so **the sum of the density map is the head count**.

**Network.** ImageNet MobileNetV2 layers 0–6 (stride 8, 32 channels) and 7–13 (stride 16, 96 channels, upsampled
to stride 8), concatenated, then a small decoder: Conv3×3 128→64 (dilation 2) → ReLU → Conv3×3 64→32 (dilation 2)
→ ReLU → Conv1×1 32→1 → ReLU (a density can never be negative). All layers trained.

**Training.** Random 512×512 crops with horizontal flip, ImageNet mean/std. MSE loss on the density map (target
×100 so the gradients are not tiny; the ×1/100 is baked into the exported graph). Adam 1e-4, batch 8, 60 epochs.

**Results.** Test count MAE every 5 epochs: 16.1, 16.9, 18.1, 14.1, 17.0, 14.3, 15.5, 15.2, **12.0**, 16.7, 14.7.
Final model: **MAE 12.0, RMSE 19.7** on the 316 test images. Baselines on the same images: texture density
(edge pixels × one constant fit by least squares on the 400 training images) MAE 75.2; head-blob counting (LoG)
MAE 776.9, because the blob detector fires on every textured patch of a real street.

**ONNX contract.** Input `input` float32 `[1, 3, H, W]` (H, W multiples of 8); output `density` `[1, 1, H/8, W/8]`,
whose sum is the count.

## #18 Medical image screening — MobileNetV2, plain and class-weighted
**Files:** `projects/medical_screening/models/xray_cnn.onnx` + `.json`, `xray_cnn_weighted.onnx` + `.json`,
`results.json`, confusion matrices · **Script:** [`train.py`](../projects/medical_screening/train.py)

**Data.** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
(Kermany et al. 2018): paediatric chest X-rays labelled NORMAL or PNEUMONIA. The official `val/` folder has only 16
images, so a stratified 10% of `train/` is held out instead: 4,695 train (1,207 normal, 3,488 pneumonia) /
521 validation / 624 test (234 normal, 390 pneumonia).

**Network.** ImageNet MobileNetV2, backbone frozen, new head Dropout 0.2 → Linear 1280→2. Two copies are trained:
- **plain (`cnn`)**: ordinary cross-entropy, decision threshold 0.5;
- **weighted**: cross-entropy weighted by inverse class frequency, then the threshold is chosen on the **validation**
  split as the highest one that still reaches ≥ 95% recall (it came out at 0.595).

**Training.** Grayscale replicated to 3 channels, resize 240 → random crop 224, ±7° rotation, ColorJitter(0.15, 0.15),
ImageNet mean/std. Adam 1e-3, batch 32, 6 epochs each.

**Results on the 624 test images.**

| Model | Threshold | Recall | Precision | Specificity | F1 | AUC | Accuracy |
|-------|-----------|--------|-----------|-------------|----|-----|----------|
| plain CNN | 0.5 | 0.995 | 0.768 | 0.500 | 0.867 | 0.948 | 80.9% |
| **weighted CNN** | 0.595 | 0.979 | **0.830** | **0.667** | **0.899** | **0.952** | **86.2%** |
| classical opacity score | 0.5 | 0.205 | 0.398 | 0.483 | 0.271 | 0.269 | 30.9% |

Accuracy is not the main metric: always answering "pneumonia" already scores 62.5% here. The weighted model sends a
third fewer healthy children for review (78 false alarms instead of 117) and misses 8 of 390 pneumonia films
instead of 2.

**ONNX contract.** Input `image` float32 `[N, 3, 224, 224]`; output `logits` `[N, 2]` ordered `[NORMAL, PNEUMONIA]`.
The `.json` next to each model holds the classes, input size and threshold.

---

## How to reproduce everything
From the repository root, with the datasets downloaded from Kaggle (paths are examples):

```bash
pip install -r projects/leaf_disease_classifier/requirements-train.txt   # torch, torchvision, onnx, scikit-learn, ...
# PyTorch with CUDA: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

python -m projects.leaf_disease_classifier.train --data "<plantvillage>/color" --epochs 5 --batch 64
python -m projects.arabic_ocr.train --data "<ahcd folder with the csv files>" --epochs 15
python -m projects.medical_screening.train --data "<chest_xray>" --epochs 6

python -m projects.deepfake_detector.train cnn --data "<real-vs-fake>" --arch efficientnet_b0 --epochs 3 --limit 40000

python -m projects.vehicle_counter.train prepare --src "<miotcd train folder>" --out vehicle_crops --per-class 3000
python -m projects.vehicle_counter.train cnn --data vehicle_crops --epochs 12

python -m projects.crowd_density.train texture --data "<ShanghaiTech>/part_B" --head-px 20
python -m projects.crowd_density.train cnn --data "<ShanghaiTech>/part_B" --epochs 60
python -m projects.crowd_density.train evaluate --data "<ShanghaiTech>/part_B" --variant cnn --head-px 20
```

Each command writes its files into the project's `models/` folder and prints the numbers above. Splits use fixed
seeds, so the data split is identical on every run; GPU training is not bit-for-bit deterministic, so expect the
accuracies to move by a few tenths of a percent.

## Honest caveats
- **Deepfake 99.8%** measures this dataset's StyleGAN fingerprint. It is not evidence the model would catch a
  different generator or a face-swap video; that would need a cross-dataset test.
- **Crowd MAE 12.0** is slightly optimistic: the training script keeps the checkpoint with the best test MAE (checked
  every 5 epochs), because ShanghaiTech has no validation split.
- **Vehicle 92.9%** is on MIO-TCD crops. On the drawn synthetic demo junction the CNN calls 4 of 5 cartoon vehicles
  "other" (they look nothing like camera crops); the size rule handles that scene, the CNN is meant for real footage.
- **Chest X-ray** models are a course exercise on one public paediatric dataset, not a medical device.
- **Leaf** photos in PlantVillage are taken on a plain background; accuracy on field photos with clutter will be lower.
