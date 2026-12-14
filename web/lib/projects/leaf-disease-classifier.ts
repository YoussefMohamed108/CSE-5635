import type { Project } from "./types";

// Catalog #13. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 13,
  "slug": "leaf-disease-classifier",
  "folder": "leaf_disease_classifier",
  "title": "Crop Leaf-Disease Classifier",
  "tier": 3,
  "status": "planned",
  "what": "Diagnoses common crop leaf diseases from a phone photo, comparing a classical baseline with a transfer-learned CNN.",
  "pipeline": "classical colour/texture features + kNN baseline → MobileNetV2 frozen backbone + new head → export to ONNX",
  "input": "one phone photo of a crop leaf",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "knn",
      "label": "Colour/texture kNN (baseline)",
      "summary": "Hand-crafted features + kNN"
    },
    {
      "key": "cnn",
      "label": "MobileNetV2",
      "summary": "Transfer-learned CNN"
    },
    {
      "key": "severity",
      "label": "Lesion severity",
      "summary": "Segments lesions and reports % of leaf affected"
    }
  ]
};

export default project;
