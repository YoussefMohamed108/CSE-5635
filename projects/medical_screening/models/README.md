# Trained models (written by `train.py` / the Kaggle notebook)

| File | Used by | What it is |
|------|---------|-----------|
| `xray_cnn.onnx` + `xray_cnn.json` | `cnn` and `occlusion` variants | MobileNetV2, frozen backbone + new head, plain loss, threshold 0.5 |
| `xray_cnn_weighted.onnx` + `xray_cnn_weighted.json` | `weighted` variant | Same network, class-weighted loss, threshold tuned on validation for >= 95% recall |
| `results.json`, `confusion_*.png` | README | Precision / recall / specificity / AUC of both CNNs and the classical score on the test split |

The JSON files hold `{"classes": ["NORMAL", "PNEUMONIA"], "input_size": 224, "threshold": t}`.
Until these exist, every variant uses the classical lung-opacity score and says "model not trained yet".

**Training record** (data, network, hyper-parameters, results, how to reproduce): [docs/MODELS.md](../../../docs/MODELS.md#18-medical-image-screening--mobilenetv2-plain-and-class-weighted).
