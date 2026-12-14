import type { Project } from "./types";

// Catalog #18. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 18,
  "slug": "medical-screening",
  "folder": "medical_screening",
  "title": "Medical Image Screening Classifier",
  "tier": 3,
  "status": "planned",
  "what": "Screens medical images as normal or abnormal with honest precision/recall reporting and interpretability.",
  "pipeline": "transfer-learned CNN → class-imbalance handling → confusion matrix, precision/recall → occlusion map",
  "input": "one chest X-ray or retinal photo",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "cnn",
      "label": "CNN (baseline)",
      "summary": "Frozen backbone + new head"
    },
    {
      "key": "weighted",
      "label": "Class-weighted",
      "summary": "Weighted loss + threshold tuned for recall"
    },
    {
      "key": "occlusion",
      "label": "Occlusion map",
      "summary": "Where the model looks"
    }
  ]
};

export default project;
