# Models for the Cairo Junction Vehicle Counter

| File | Made by | Used by |
|------|---------|---------|
| `vehicle_cnn.onnx` | `notebooks/kaggle_vehicle_cnn.ipynb` (MobileNetV3-Small trained on the public MIO-TCD crops, ~6 MB) | `cnn` variant, and `main.py VIDEO --variant cnn` |
| `vehicle_classes.json` | same run; the class order of the model's output, e.g. `["bus/truck", "car", "motorbike", "other", "van"]` | `cnn` variant |

Neither file exists until the model is trained; the `cnn` variant then falls back to the size rule and says so.
ONNX contract: input `input` float32 `[N, 3, 96, 96]` RGB, ImageNet mean/std; output `logits` `[N, C]`.

**Training record** (data, network, hyper-parameters, results, how to reproduce): [docs/MODELS.md](../../../docs/MODELS.md#16-cairo-junction-vehicle-counter--mobilenetv3-small).
