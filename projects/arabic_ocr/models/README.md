# Trained models (written by `train.py` / the Kaggle notebook)

| File | Used by | What it is |
|------|---------|-----------|
| `ahcd_cnn.onnx` | `cnn` and `word` variants (`model.py`) | Small CNN, input `(N, 1, 32, 32)` white-on-black glyphs in [0, 1], ~2.5 MB |
| `ahcd_labels.json` | `model.py` | `{"classes": ["alif", ..., "yaa"], "input_size": 32}` (AHCD order) |
| `hog_svm_ahcd.npz` | `hog_svm` variant | Linear SVM weights `W` (28x324) and `b` (28) trained on AHCD HOG features |
| `results.json`, `confusion_*.png` | README | Test accuracy of both on the official AHCD test split |

Until these exist, `hog_svm` uses the font bootstrap in `samples/hog_svm_fonts.npz` and `cnn` says
"model not trained yet" and shows the HOG + SVM answer.

**Training record** (data, network, hyper-parameters, results, how to reproduce): [docs/MODELS.md](../../../docs/MODELS.md#14-arabic-handwritten-character-classifier--small-cnn).
