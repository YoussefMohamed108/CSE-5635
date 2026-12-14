import type { Project } from "./types";

// Catalog #6. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 6,
  "slug": "court-view",
  "folder": "court_view",
  "title": "Court Lines & Top-Down Tactical View",
  "tier": 1,
  "status": "live",
  "what": "Detects a sports court's line markings in one photo and warps it into a top-down tactical diagram.",
  "pipeline": "colour/edge line segmentation → Hough lines → match to a court template → homography → top-down warp",
  "input": "one photo of a futsal court from the stands (Position heat-map: up to 10 frames from the same fixed camera)",
  "minImages": 1,
  "maxImages": 10,
  "variants": [
    {
      "key": "template",
      "label": "Template match (baseline)",
      "summary": "Hough lines matched to a court model"
    },
    {
      "key": "colour",
      "label": "Colour-segmented lines",
      "summary": "Court-line colour mask before Hough"
    },
    {
      "key": "heatmap",
      "label": "Position heat-map",
      "summary": "Accumulates projected positions into a top-down heat-map"
    }
  ],
  "samples": [
    "/samples/court-view/template-detected.jpg",
    "/samples/court-view/top-down.jpg",
    "/samples/court-view/colour-busy-stands.jpg",
    "/samples/court-view/heatmap.jpg"
  ]
};

export default project;
