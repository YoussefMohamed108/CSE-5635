import type { Project } from "./types";

// Catalog #7. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 7,
  "slug": "parking-occupancy",
  "folder": "parking_occupancy",
  "title": "Smart Parking Occupancy",
  "tier": 2,
  "status": "planned",
  "what": "Reports which marked parking bays are occupied from one fixed camera.",
  "pipeline": "bay ROIs (once) → edge density / MOG2 per bay → occupied/free → temporal smoothing (video)",
  "input": "one frame from the fixed car-park camera (bay layout in samples/)",
  "minImages": 1,
  "maxImages": 1,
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
  ]
};

export default project;
