import type { Project } from "./types";

// Catalog #1. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 1,
  "slug": "document-scanner",
  "folder": "document_scanner",
  "title": "Document & ID Scanner",
  "tier": 1,
  "status": "live",
  "what": "Turns an angled phone photo of a page or ID card into a flat, rectified scan (the CamScanner problem).",
  "pipeline": "Canny edges → largest 4-corner contour → homography → warpPerspective → adaptive threshold",
  "input": "one photo of a page or ID card taken at an angle",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "contour",
      "label": "Contour (baseline)",
      "summary": "Largest 4-corner contour"
    },
    {
      "key": "hough",
      "label": "Hough corners",
      "summary": "Intersect the 4 strongest Hough lines; survives torn or occluded corners"
    },
    {
      "key": "receipt",
      "label": "Receipt mode",
      "summary": "Shadow removal by background division before thresholding"
    }
  ],
  "options": [
    {
      "key": "mode",
      "label": "Output",
      "choices": [
        { "value": "bw", "label": "Scanned (black & white)" },
        { "value": "color", "label": "Rectified colour" }
      ]
    }
  ],
  "samples": ["/samples/document-scanner/detected.jpg", "/samples/document-scanner/scan.jpg"]
};

export default project;
