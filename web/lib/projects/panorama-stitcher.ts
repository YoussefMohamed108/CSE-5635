import type { Project } from "./types";

// Catalog #3. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 3,
  "slug": "panorama-stitcher",
  "folder": "panorama_stitcher",
  "title": "Campus Panorama Stitcher",
  "tier": 1,
  "status": "live",
  "what": "Stitches several overlapping photos of a landmark or the MSA campus into one wide panorama.",
  "pipeline": "SIFT detect+match → ratio test → RANSAC homography → inverse warping → feather blending (3+ images)",
  "input": "2–6 overlapping photos (~40% overlap), left to right",
  "minImages": 2,
  "maxImages": 6,
  "variants": [
    {
      "key": "planar",
      "label": "Planar (baseline)",
      "summary": "Homography warp onto the middle image"
    },
    {
      "key": "cylindrical",
      "label": "Cylindrical",
      "summary": "Cylindrical projection first; less stretching for wide pans"
    },
    {
      "key": "multiband",
      "label": "Multi-band blend",
      "summary": "Laplacian-pyramid blending instead of feathering"
    }
  ],
  "samples": [
    "/samples/panorama-stitcher/planar.jpg",
    "/samples/panorama-stitcher/cylindrical.jpg",
    "/samples/panorama-stitcher/multiband.jpg",
    "/samples/panorama-stitcher/matches.jpg"
  ]
};

export default project;
