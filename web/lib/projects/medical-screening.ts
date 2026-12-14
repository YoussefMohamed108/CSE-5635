import type { Project } from "./types";

// Catalog #18. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 18,
  "slug": "medical-screening",
  "folder": "medical_screening",
  "title": "Medical Image Screening Classifier",
  "tier": 3,
  "status": "live",
  "what": "Screens medical images as normal or abnormal with honest precision/recall reporting and interpretability.",
  "pipeline": "Chest X-ray → MobileNetV2 (frozen + new head) → P(pneumonia) → threshold → occlusion map · classical lung-opacity score until the CNN is trained",
  "input": "one frontal chest X-ray (PA view)",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "cnn",
      "label": "CNN (baseline)",
      "summary": "Frozen MobileNetV2 + new head, plain cross-entropy, threshold 0.5"
    },
    {
      "key": "weighted",
      "label": "Class-weighted",
      "summary": "Inverse-frequency loss weights + threshold tuned on validation for ≥95% recall"
    },
    {
      "key": "occlusion",
      "label": "Occlusion map",
      "summary": "Slides a grey patch over the film and maps how much P(pneumonia) drops: where the model looks"
    }
  ],
  "samples": ["/samples/medical-screening/screening-card.jpg", "/samples/medical-screening/occlusion-map.jpg"]
};

export default project;
