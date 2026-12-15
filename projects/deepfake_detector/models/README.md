# Models for the Deepfake Face-Frame Detector

| File | Made by | In git? | Used by |
|------|---------|---------|---------|
| `fft_logreg.json` | `python -m projects.deepfake_detector.train fft --synthetic` (shipped) or `--data DIR` (Kaggle) | yes (2 kB) | `fft`, and `occlusion` when there is no CNN |
| `deepfake_cnn.onnx` | `notebooks/kaggle_deepfake_cnn.ipynb` | add it after training (~16 MB for EfficientNet-B0) | `cnn`, `occlusion` |
| `face_detection_yunet.onnx` | downloaded by the same notebook (OpenCV Zoo, MIT) | optional (230 kB) | face crop in every variant |

ONNX contract for `deepfake_cnn.onnx`: input `input` float32 `[N, 3, 224, 224]`, RGB, ImageNet mean/std;
output `logits` float32 `[N, 2]` ordered `[real, fake]` (a single fake logit `[N, 1]` also works).
Files over 100 MB cannot go on GitHub; use `--arch mobilenet_v3_small` (~6 MB) if size matters.

**Training record** (data, network, hyper-parameters, results, how to reproduce): [docs/MODELS.md](../../../docs/MODELS.md#15-deepfake-face-frame-detector--efficientnet-b0).
