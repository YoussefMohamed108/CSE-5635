import type { Project } from "./types";

// Catalog #12. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 12,
  "slug": "ar-guide",
  "folder": "ar_guide",
  "title": "AR Museum & Campus Guide",
  "tier": 2,
  "status": "planned",
  "what": "Finds a known marker in a photo, estimates the camera pose and anchors an info overlay to it.",
  "pipeline": "camera calibration → marker detection (ArUco / homography) → solvePnP pose → render a 3D-anchored overlay",
  "input": "one photo containing a printed ArUco marker or known exhibit label",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "aruco",
      "label": "ArUco (baseline)",
      "summary": "Detect ArUco marker + solvePnP"
    },
    {
      "key": "orb",
      "label": "Natural marker",
      "summary": "ORB matching to a photo of the exhibit label"
    },
    {
      "key": "multi",
      "label": "Multi-marker",
      "summary": "Different overlay per marker id"
    }
  ]
};

export default project;
