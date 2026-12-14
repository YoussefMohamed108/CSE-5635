import type { Project } from "./types";

// Catalog #8. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 8,
  "slug": "produce-sizer",
  "folder": "produce_sizer",
  "title": "Photogrammetric Produce Sizer",
  "tier": 2,
  "status": "live",
  "what": "Measures the real size of fruit or produce from one calibrated photo, for quality grading.",
  "pipeline": "camera calibration (once) → reference object → Otsu/GrabCut segmentation → back-project to mm",
  "input": "one photo of produce next to a bank/ID card (85.6 × 54 mm) on a flat surface, taken roughly from above",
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
  ],
  "samples": ["/samples/produce-sizer/otsu.jpg", "/samples/produce-sizer/otsu_clutter.jpg", "/samples/produce-sizer/grabcut_clutter.jpg"]
};

export default project;
