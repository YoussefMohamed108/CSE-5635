import type { Project } from "./types";

// Catalog #10. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 10,
  "slug": "hdr-fusion",
  "folder": "hdr_fusion",
  "title": "Desert HDR Fusion",
  "tier": 2,
  "status": "planned",
  "what": "Merges an exposure bracket so harsh sun and deep shadow keep detail in one image.",
  "pipeline": "align → linearise (undo gamma) → weighted merge → tone-map to 8-bit",
  "input": "a 3–5 shot exposure bracket of one scene",
  "minImages": 3,
  "maxImages": 5,
  "variants": [
    {
      "key": "debevec",
      "label": "Debevec merge (baseline)",
      "summary": "Radiance map + tone mapping"
    },
    {
      "key": "mertens",
      "label": "Mertens fusion",
      "summary": "Exposure fusion, no camera response needed"
    },
    {
      "key": "single",
      "label": "Single-shot pseudo-HDR",
      "summary": "Local tone mapping of one exposure"
    }
  ]
};

export default project;
