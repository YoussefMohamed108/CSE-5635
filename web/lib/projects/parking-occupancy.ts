import type { Project } from "./types";

// Catalog #7. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 7,
  "slug": "parking-occupancy",
  "folder": "parking_occupancy",
  "title": "Smart Parking Occupancy",
  "tier": 2,
  "status": "live",
  "what": "Reports which marked parking bays are occupied from one fixed camera.",
  "pipeline": "bay ROIs (once) → edge density / MOG2 per bay → occupied/free → temporal smoothing (video)",
  "input": "one frame from the fixed car-park camera, or 2–5 frames (for MOG2 the first should show the lot empty; the last is classified)",
  "minImages": 1,
  "maxImages": 5,
  "variants": [
    {
      "key": "edges",
      "label": "Edge density (baseline)",
      "summary": "Canny edge density per bay"
    },
    {
      "key": "mog2",
      "label": "MOG2 background",
      "summary": "Background model per bay over frames"
    },
    {
      "key": "texture",
      "label": "Colour variance",
      "summary": "Local colour variance per bay; robust to shadows"
    }
  ],
  "samples": ["/samples/parking-occupancy/edges.jpg", "/samples/parking-occupancy/texture_shadow.jpg", "/samples/parking-occupancy/mog2_mask.jpg"]
};

export default project;
