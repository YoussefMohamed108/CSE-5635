import type { Project } from "./types";

// Catalog #2. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 2,
  "slug": "lane-detector",
  "folder": "lane_detector",
  "title": "Ring-Road Lane Detector",
  "tier": 1,
  "status": "live",
  "what": "Classical, explainable lane-marking detector for dashcam footage that a regulator could audit line by line.",
  "pipeline": "grayscale+blur → Canny → trapezoid ROI → HoughLinesP → slope-based left/right split → temporal smoothing (video)",
  "input": "one dashcam frame (full video runs from the CLI)",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "hough",
      "label": "Hough lines (baseline)",
      "summary": "Straight-line lanes from HoughLinesP"
    },
    {
      "key": "curved",
      "label": "Curved lanes",
      "summary": "Bird's-eye warp + sliding windows + 2nd-order polynomial fit"
    },
    {
      "key": "night",
      "label": "Night mode",
      "summary": "HSV white/yellow masks + CLAHE before edges"
    }
  ],
  "samples": [
    "/samples/lane-detector/hough-day.jpg",
    "/samples/lane-detector/curved.jpg",
    "/samples/lane-detector/curved-birdseye.jpg",
    "/samples/lane-detector/night.jpg"
  ]
};

export default project;
