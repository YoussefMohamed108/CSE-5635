# Trained models (written by `train.py` / the Kaggle notebook)

| File | Used by | What it is |
|------|---------|-----------|
| `leaf_mobilenetv2.onnx` | `cnn` variant (`model.py`) | MobileNetV2, frozen ImageNet backbone + new head, ~9 MB |
| `leaf_labels.json` | `model.py` | `{"classes": [...38 PlantVillage classes...], "input_size": 224}` |
| `knn_bank.npz` | `knn` variant | 60 PlantVillage training leaves per class as 36-dim feature vectors |
| `results.json`, `confusion_*.png` | README | Test accuracy of the CNN and the kNN baseline on the same split |

Until these exist, `knn` uses procedural prototypes and `cnn` says "model not trained yet" and shows kNN.

**Training record** (data, network, hyper-parameters, results, how to reproduce): [docs/MODELS.md](../../../docs/MODELS.md#13-crop-leaf-disease-classifier--mobilenetv2).
