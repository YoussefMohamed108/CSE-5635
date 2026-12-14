import type { Project } from "./types";

// Catalog #17. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 17,
  "slug": "crowd-density",
  "folder": "crowd_density",
  "title": "Crowd Density Estimator",
  "tier": 3,
  "status": "planned",
  "what": "Estimates crowd density from an elevated view and flags safe / caution / overcrowded zones.",
  "pipeline": "edge/texture density baseline → blob counting → lightweight CNN density regression → heat-map + thresholds",
  "input": "one elevated-view crowd photo",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "texture",
      "label": "Texture density (baseline)",
      "summary": "Edge/texture density per cell"
    },
    {
      "key": "blobs",
      "label": "Head-blob counting",
      "summary": "LoG blob detection"
    },
    {
      "key": "cnn",
      "label": "CNN density map",
      "summary": "Lightweight density regression"
    }
  ]
};

export default project;
