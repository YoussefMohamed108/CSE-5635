import type { Project } from "./types";

// Catalog #8. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 8,
  "slug": "produce-sizer",
  "folder": "produce_sizer",
  "title": "Photogrammetric Produce Sizer",
  "tier": 2,
  "status": "planned",
  "what": "Measures the real size of fruit or produce from one calibrated photo, for quality grading.",
  "pipeline": "camera calibration (once) → reference object → Otsu/GrabCut segmentation → back-project to mm",
  "input": "one photo of produce next to a reference card on a flat surface",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "otsu",
      "label": "Otsu (baseline)",
      "summary": "Global threshold segmentation"
    },
    {
      "key": "grabcut",
      "label": "GrabCut",
      "summary": "Graph-cut segmentation for cluttered backgrounds"
    },
    {
      "key": "ripeness",
      "label": "Size + ripeness",
      "summary": "Adds a hue-based ripeness grade"
    }
  ]
};

export default project;
