import type { Project } from "./types";

// Catalog #11. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 11,
  "slug": "isp-demo",
  "folder": "isp_demo",
  "title": "Build-Your-Own ISP",
  "tier": 2,
  "status": "planned",
  "what": "Interactive camera image-signal-processor: watch black level, demosaic, white balance and gamma applied stage by stage.",
  "pipeline": "black level → demosaic → white balance (gray-world) → gamma → (optional) tone curve; slider picks the stage",
  "input": "a RAW-like or simulated Bayer image (samples bundled)",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "bilinear",
      "label": "Bilinear demosaic (baseline)",
      "summary": "Simple interpolation"
    },
    {
      "key": "malvar",
      "label": "Edge-aware demosaic",
      "summary": "Malvar–He–Cutler gradient-corrected filters"
    },
    {
      "key": "night",
      "label": "Night mode",
      "summary": "Adds denoising before gamma"
    }
  ]
};

export default project;
