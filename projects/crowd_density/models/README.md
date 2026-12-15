# Models for the Crowd Density Estimator

| File | Made by | In git? | Used by |
|------|---------|---------|---------|
| `texture_calibration.json` | `python -m projects.crowd_density.train texture --synthetic` (shipped) or `--data part_B` (Kaggle) | yes | `texture` |
| `crowd_cnn.onnx` | `notebooks/kaggle_crowd_cnn.ipynb` (MobileNetV2 encoder, ~7 MB) | add after training | `cnn` |

The `blobs` variant has no learned parameters (only `head_px` and `blob_threshold`).
ONNX contract: input `input` float32 `[1, 3, H, W]` RGB, ImageNet mean/std, H and W multiples of 8;
output `density` `[1, 1, H/8, W/8]`; its sum is the head count.

**Training record** (data, network, hyper-parameters, results, how to reproduce): [docs/MODELS.md](../../../docs/MODELS.md#17-crowd-density-estimator--mobilenetv2-density-regressor).
