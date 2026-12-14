import type { Project } from "./types";

// Catalog #9. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 9,
  "slug": "id-rectifier",
  "folder": "id_rectifier",
  "title": "Pilgrim ID & Luggage-Tag Rectifier",
  "tier": 2,
  "status": "planned",
  "what": "Rectifies ID cards and luggage tags shot in harsh sun and shadow so their text becomes readable.",
  "pipeline": "homography rectification → white balance → CLAHE local contrast → (optional) OCR",
  "input": "one photo of an ID card or luggage tag in harsh outdoor light",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "clahe",
      "label": "CLAHE (baseline)",
      "summary": "Local contrast equalisation"
    },
    {
      "key": "retinex",
      "label": "Retinex",
      "summary": "Multi-scale retinex removes uneven illumination"
    },
    {
      "key": "grayworld",
      "label": "Gray-world + gamma",
      "summary": "Global white balance and gamma only"
    }
  ]
};

export default project;
