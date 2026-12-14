import type { Project } from "./types";

// Catalog #11. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 11,
  "slug": "isp-demo",
  "folder": "isp_demo",
  "title": "Build-Your-Own ISP",
  "tier": 2,
  "status": "live",
  "what": "Interactive camera image-signal-processor: watch black level, demosaic, white balance and gamma applied stage by stage.",
  "pipeline": "black level → demosaic → white balance (gray-world) → gamma → tone curve; every stage is shown",
  "input": "any photo (it is turned into a simulated Bayer RAW), or a grey RGGB mosaic",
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
  ],
  "options": [
    {
      "key": "light",
      "label": "Light",
      "choices": [
        { "value": "day", "label": "Daylight" },
        { "value": "low", "label": "Low light (8× gain, noisy)" }
      ]
    }
  ],
  "samples": ["/samples/isp-demo/raw.jpg", "/samples/isp-demo/demosaiced.jpg", "/samples/isp-demo/malvar.jpg", "/samples/isp-demo/night_low.jpg"]
};

export default project;
