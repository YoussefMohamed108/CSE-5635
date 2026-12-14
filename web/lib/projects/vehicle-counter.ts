import type { Project } from "./types";

// Catalog #16. Edit freely: only this project reads this file.
const project: Project = {
  "catalog": 16,
  "slug": "vehicle-counter",
  "folder": "vehicle_counter",
  "title": "Cairo Junction Vehicle Counter",
  "tier": 3,
  "status": "live",
  "what": "Detects, counts and classifies vehicles at a junction from one fixed camera.",
  "pipeline": "road background from the frames → MOG2 foreground + morphology → blobs → size rule or CNN crop classifier → line-crossing count and speed",
  "input": "1–3 consecutive frames from a fixed junction camera (full video via CLI)",
  "minImages": 1,
  "maxImages": 3,
  "variants": [
    {
      "key": "mog2",
      "label": "MOG2 + size rule (baseline)",
      "summary": "Class by blob size"
    },
    {
      "key": "cnn",
      "label": "CNN classifier",
      "summary": "Classifies each blob crop"
    },
    {
      "key": "speed",
      "label": "Speed estimate",
      "summary": "Displacement between frames with calibrated scale"
    }
  ],
  "options": [
    {
      "key": "frame_gap",
      "label": "Video frames between uploads",
      "choices": [
        {
          "value": "1",
          "label": "1 (consecutive)"
        },
        {
          "value": "4",
          "label": "4 (bundled samples)"
        },
        {
          "value": "12",
          "label": "12 (~0.5 s)"
        },
        {
          "value": "25",
          "label": "25 (~1 s)"
        }
      ]
    },
    {
      "key": "line_frac",
      "label": "Counting line",
      "choices": [
        {
          "value": "0.5",
          "label": "Middle"
        },
        {
          "value": "0.33",
          "label": "Upper third"
        },
        {
          "value": "0.67",
          "label": "Lower third"
        }
      ]
    }
  ],
  "samples": ["/samples/vehicle-counter/detections.jpg", "/samples/vehicle-counter/mask.jpg", "/samples/vehicle-counter/speed.jpg"]
};

export default project;
