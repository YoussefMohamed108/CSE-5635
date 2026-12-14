import type { Project } from "./types";

// Catalog #14. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 14,
  "slug": "arabic-ocr",
  "folder": "arabic_ocr",
  "title": "Arabic Handwritten Character Classifier",
  "tier": 3,
  "status": "planned",
  "what": "Segments and classifies handwritten Arabic characters, comparing a classical baseline with a CNN.",
  "pipeline": "binarise → connected components → HOG + SVM baseline → small CNN / transfer-learned classifier",
  "input": "one photo or drawing of Arabic handwritten characters",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "hog_svm",
      "label": "HOG + SVM (baseline)",
      "summary": "Classical features"
    },
    {
      "key": "cnn",
      "label": "CNN",
      "summary": "Small CNN trained on AHCD"
    },
    {
      "key": "word",
      "label": "Word reader",
      "summary": "Segments a word into characters and reads them in order"
    }
  ]
};

export default project;
