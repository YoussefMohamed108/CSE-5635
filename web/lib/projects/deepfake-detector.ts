import type { Project } from "./types";

// Catalog #15. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 15,
  "slug": "deepfake-detector",
  "folder": "deepfake_detector",
  "title": "Deepfake Face-Frame Detector",
  "tier": 3,
  "status": "planned",
  "what": "Classifies whether a face in a frame is real or manipulated, and shows where the evidence is.",
  "pipeline": "face detection + crop → frequency-domain baseline → transfer-learned CNN → occlusion map",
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
  ]
};

export default project;
