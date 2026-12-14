import type { Project } from "./types";

// Catalog #5. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 5,
  "slug": "bubble-sheet-grader",
  "folder": "bubble_sheet_grader",
  "title": "Bubble-Sheet Exam Grader",
  "tier": 1,
  "status": "live",
  "what": "Grades photographed multiple-choice bubble sheets against an answer key, with per-question item analysis.",
  "pipeline": "4 corner markers → homography rectify → adaptive threshold → bubble contours → fill ratio → score vs key",
  "input": "one or more photos of filled bubble sheets (print the template first; Item analysis needs a class batch)",
  "minImages": 1,
  "maxImages": 30,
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
  ],
  "samples": [
    "/samples/bubble-sheet-grader/standard.jpg",
    "/samples/bubble-sheet-grader/review.jpg",
    "/samples/bubble-sheet-grader/heatmap.png",
    "/samples/bubble-sheet-grader/template.png"
  ]
};

export default project;
