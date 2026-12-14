import type { Project } from "./types";

// Catalog #13. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 13,
  "slug": "leaf-disease-classifier",
  "folder": "leaf_disease_classifier",
  "title": "Crop Leaf-Disease Classifier",
  "tier": 3,
  "status": "live",
  "what": "Diagnoses common crop leaf diseases from a phone photo, comparing a classical baseline with a transfer-learned CNN.",
  "pipeline": "Segment leaf (Otsu on saturation) → colour/LBP features → kNN baseline · MobileNetV2 (frozen + new head) → ONNX · lesion segmentation for severity",
  "input": "one phone photo of a crop leaf",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "knn",
      "label": "Colour/texture kNN (baseline)",
      "summary": "36 hand-crafted colour + LBP texture features, distance-weighted kNN"
    },
    {
      "key": "cnn",
      "label": "MobileNetV2",
      "summary": "Transfer-learned CNN on PlantVillage, run with onnxruntime (falls back to kNN until trained)"
    },
    {
      "key": "severity",
      "label": "Lesion severity",
      "summary": "No classifier: segments lesions and yellowing, reports % of the leaf affected and a 0–4 grade"
    }
  ],
  "samples": ["/samples/leaf-disease-classifier/knn-prediction.jpg", "/samples/leaf-disease-classifier/severity-overlay.jpg"]
};

export default project;
