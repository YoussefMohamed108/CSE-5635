import type { Project } from "./types";

// Catalog #16. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 16,
  "slug": "vehicle-counter",
  "folder": "vehicle_counter",
  "title": "Cairo Junction Vehicle Counter",
  "tier": 3,
  "status": "planned",
  "what": "Detects, counts and classifies vehicles at a junction from one fixed camera.",
  "pipeline": "MOG2 background subtraction + morphology → blob detection → CNN crop classifier → line-crossing counter",
  "input": "1–3 consecutive frames from a fixed junction camera (full video via CLI)",
  "minImages": 1,
  "maxImages": 3,
  "variants": [
    {
      "key": "mog2",
      "label": "MOG2 + size rule (baseline)",
      "summary": "Class by blob size"
    },
    {
      "key": "cnn",
      "label": "CNN classifier",
      "summary": "Classifies each blob crop"
    },
    {
      "key": "speed",
      "label": "Speed estimate",
      "summary": "Displacement between frames with calibrated scale"
    }
  ]
};

export default project;
