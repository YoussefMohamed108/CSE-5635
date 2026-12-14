import type { Project } from "./types";

// Catalog #17. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 17,
  "slug": "crowd-density",
  "folder": "crowd_density",
  "title": "Crowd Density Estimator",
  "tier": 3,
  "status": "live",
  "what": "Estimates crowd density from an elevated view and flags safe / caution / overcrowded zones.",
  "pipeline": "Canny texture / LoG head blobs / CNN density map → people per cell → people per m² → safe / caution / overcrowded",
  "input": "one elevated-view crowd photo",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "texture",
      "label": "Texture density (baseline)",
      "summary": "Edge/texture density per cell"
    },
    {
      "key": "blobs",
      "label": "Head-blob counting",
      "summary": "LoG blob detection"
    },
    {
      "key": "cnn",
      "label": "CNN density map",
      "summary": "Lightweight density regression"
    }
  ],
  "options": [
    {
      "key": "head_px",
      "label": "Head size in the photo",
      "choices": [
        {
          "value": "13",
          "label": "Small (~13 px, high camera)"
        },
        {
          "value": "20",
          "label": "Medium (~20 px)"
        },
        {
          "value": "30",
          "label": "Large (~30 px, low camera)"
        }
      ]
    },
    {
      "key": "px_per_m",
      "label": "Ground scale",
      "choices": [
        {
          "value": "50",
          "label": "50 px per metre"
        },
        {
          "value": "25",
          "label": "25 px per metre (wide view)"
        },
        {
          "value": "100",
          "label": "100 px per metre (close view)"
        }
      ]
    }
  ],
  "samples": ["/samples/crowd-density/zones.jpg", "/samples/crowd-density/heatmap.jpg", "/samples/crowd-density/heads.jpg"]
};

export default project;
