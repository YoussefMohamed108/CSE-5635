import type { Project } from "./types";

// Catalog #14. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 14,
  "slug": "arabic-ocr",
  "folder": "arabic_ocr",
  "title": "Arabic Handwritten Character Classifier",
  "tier": 3,
  "status": "live",
  "what": "Segments and classifies handwritten Arabic characters, comparing a classical baseline with a CNN.",
  "pipeline": "Otsu binarise → crop + normalise to 32×32 (dots kept) → HOG + linear SVM baseline · small CNN on AHCD → ONNX · word segmentation right-to-left",
  "input": "one photo or drawing of Arabic handwritten characters",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "hog_svm",
      "label": "HOG + SVM (baseline)",
      "summary": "324-value HOG descriptor + linear SVM (one-vs-rest)"
    },
    {
      "key": "cnn",
      "label": "CNN",
      "summary": "Small 4-conv CNN trained on AHCD, run with onnxruntime (falls back to HOG+SVM until trained)"
    },
    {
      "key": "word",
      "label": "Word reader",
      "summary": "Splits a word into letters (components + thin-joint cuts), attaches dots, reads right-to-left"
    }
  ],
  "samples": ["/samples/arabic-ocr/hog-cells.jpg", "/samples/arabic-ocr/word-letters.jpg"]
};

export default project;
