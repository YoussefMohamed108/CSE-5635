import type { Project } from "./types";

// Catalog #4. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 4,
  "slug": "coin-counter",
  "folder": "coin_counter",
  "title": "Egyptian Coin Counter",
  "tier": 1,
  "status": "live",
  "what": "Counts scattered Egyptian coins from one overhead photo, sorts them by denomination and totals their value.",
  "pipeline": "Gaussian blur → HoughCircles → radius binning calibrated on an in-frame reference → total value",
  "input": "one overhead photo of coins on a plain background with a reference object",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "hough",
      "label": "HoughCircles (baseline)",
      "summary": "Radius binning against a reference"
    },
    {
      "key": "watershed",
      "label": "Watershed",
      "summary": "Distance transform + watershed separates touching coins"
    },
    {
      "key": "colour",
      "label": "Colour check",
      "summary": "Adds a hue/saturation test for similar-sized coins"
    }
  ],
  "samples": [
    "/samples/coin-counter/hough.jpg",
    "/samples/coin-counter/watershed.jpg",
    "/samples/coin-counter/watershed-regions.jpg",
    "/samples/coin-counter/colour.jpg"
  ]
};

export default project;
