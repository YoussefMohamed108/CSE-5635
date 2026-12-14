import type { Project } from "./types";

// Catalog #15. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 15,
  "slug": "deepfake-detector",
  "folder": "deepfake_detector",
  "title": "Deepfake Face-Frame Detector",
  "tier": 3,
  "status": "live",
  "what": "Classifies whether a face in a frame is real or manipulated, and shows where the evidence is.",
  "pipeline": "face crop → azimuthal FFT spectrum + logistic regression → transfer-learned CNN (ONNX) → occlusion evidence map",
  "input": "one video frame containing a face",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "fft",
      "label": "Frequency baseline",
      "summary": "FFT spectrum features + logistic regression"
    },
    {
      "key": "cnn",
      "label": "CNN",
      "summary": "Transfer-learned real/fake classifier"
    },
    {
      "key": "occlusion",
      "label": "Evidence map",
      "summary": "Occlusion map over the face"
    }
  ],
  "samples": ["/samples/deepfake-detector/real.jpg", "/samples/deepfake-detector/fake.jpg", "/samples/deepfake-detector/evidence.jpg"]
};

export default project;
