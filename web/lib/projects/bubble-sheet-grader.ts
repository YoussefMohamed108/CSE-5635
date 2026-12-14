import type { Project } from "./types";

// Catalog #5. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 5,
  "slug": "bubble-sheet-grader",
  "folder": "bubble_sheet_grader",
  "title": "Bubble-Sheet Exam Grader",
  "tier": 1,
  "status": "planned",
  "what": "Grades photographed multiple-choice bubble sheets against an answer key, with per-question item analysis.",
  "pipeline": "4 corner markers → homography rectify → adaptive threshold → bubble contours → fill ratio → score vs key",
  "input": "one photo of a filled bubble sheet (template in samples/)",
  "minImages": 1,
  "maxImages": 1,
  "variants": [
    {
      "key": "standard",
      "label": "Standard grading",
      "summary": "Fill ratio vs answer key"
    },
    {
      "key": "review",
      "label": "Ambiguity review",
      "summary": "Flags double or faint marks instead of guessing"
    },
    {
      "key": "analytics",
      "label": "Item analysis",
      "summary": "Per-question facility heat-map across a batch"
    }
  ]
};

export default project;
