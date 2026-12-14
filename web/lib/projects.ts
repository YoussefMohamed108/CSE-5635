// Keep in sync with docs/projects.json and the table in the root README.
export type Tier = 1 | 2 | 3;
export type Status = "live" | "in-progress" | "planned";

export interface Project {
  n: number;
  slug: string; // URL + API slug
  title: string;
  catalog: number; // number in the course project catalog
  tier: Tier;
  status: Status;
  what: string;
  pipeline: string;
  input: string;
  minImages: number;
  maxImages: number;
  /** Simple dropdown options sent to the backend as params. */
  options?: { key: string; label: string; choices: { value: string; label: string }[] }[];
  /** Saved example outputs in web/public, shown when the backend is offline. */
  samples?: string[];
}

export const projects: Project[] = [
  {
    n: 1,
    slug: "document-scanner",
    title: "Document & ID Scanner",
    catalog: 1,
    tier: 1,
    status: "live",
    what: "Turns an angled phone photo of a page or ID card into a flat, rectified scan (the CamScanner problem).",
    pipeline: "Canny edges → largest 4-corner contour → homography → warpPerspective → adaptive threshold",
    input: "one photo of a page or ID card taken at an angle",
    minImages: 1,
    maxImages: 1,
    options: [
      {
        key: "mode",
        label: "Output",
        choices: [
          { value: "bw", label: "Scanned (black & white)" },
          { value: "color", label: "Rectified colour" },
        ],
      },
    ],
    samples: ["/samples/document-scanner/detected.jpg", "/samples/document-scanner/scan.jpg"],
  },
  {
    n: 2,
    slug: "lane-detector",
    title: "Ring-Road Lane Detector",
    catalog: 2,
    tier: 1,
    status: "planned",
    what: "Classical, explainable lane-marking detector for dashcam footage that a regulator could audit line by line.",
    pipeline: "grayscale+blur → Canny → trapezoid ROI → HoughLinesP → slope-based left/right split → temporal smoothing (video)",
    input: "one dashcam frame (full video runs from the CLI)",
    minImages: 1,
    maxImages: 1,
  },
  {
    n: 3,
    slug: "panorama-stitcher",
    title: "Campus Panorama Stitcher",
    catalog: 3,
    tier: 1,
    status: "planned",
    what: "Stitches several overlapping photos of a landmark or the MSA campus into one wide panorama.",
    pipeline: "SIFT detect+match → ratio test → RANSAC homography → inverse warping → feather blending (3+ images)",
    input: "2–6 overlapping photos (~40% overlap), left to right",
    minImages: 2,
    maxImages: 6,
  },
  {
    n: 4,
    slug: "coin-counter",
    title: "Egyptian Coin Counter",
    catalog: 4,
    tier: 1,
    status: "planned",
    what: "Counts scattered Egyptian coins from one overhead photo, sorts them by denomination and totals their value.",
    pipeline: "Gaussian blur → HoughCircles → radius binning calibrated on an in-frame reference → total value",
    input: "one overhead photo of coins on a plain background with a reference object",
    minImages: 1,
    maxImages: 1,
  },
  {
    n: 5,
    slug: "bubble-sheet-grader",
    title: "Bubble-Sheet Exam Grader",
    catalog: 5,
    tier: 1,
    status: "planned",
    what: "Grades photographed multiple-choice bubble sheets against an answer key, with per-question item analysis.",
    pipeline: "4 corner markers → homography rectify → adaptive threshold → bubble contours → fill ratio → score vs key",
    input: "one photo of a filled bubble sheet (template in samples/)",
    minImages: 1,
    maxImages: 1,
  },
  {
    n: 6,
    slug: "isp-demo",
    title: "Build-Your-Own ISP",
    catalog: 11,
    tier: 2,
    status: "planned",
    what: "Interactive camera image-signal-processor: watch black level, demosaic, white balance and gamma applied stage by stage.",
    pipeline: "black level → demosaic → white balance (gray-world) → gamma → (optional) tone curve; slider picks the stage",
    input: "a RAW-like or simulated Bayer image (samples bundled)",
    minImages: 1,
    maxImages: 1,
  },
  {
    n: 7,
    slug: "hdr-fusion",
    title: "Desert HDR Fusion",
    catalog: 10,
    tier: 2,
    status: "planned",
    what: "Merges an exposure bracket so harsh sun and deep shadow keep detail in one image.",
    pipeline: "align → linearise (undo gamma) → weighted merge → tone-map to 8-bit",
    input: "a 3–5 shot exposure bracket of one scene",
    minImages: 3,
    maxImages: 5,
  },
  {
    n: 8,
    slug: "produce-sizer",
    title: "Photogrammetric Produce Sizer",
    catalog: 8,
    tier: 2,
    status: "planned",
    what: "Measures the real size of fruit or produce from one calibrated photo, for quality grading.",
    pipeline: "camera calibration (once) → reference object → Otsu/GrabCut segmentation → back-project to mm",
    input: "one photo of produce next to a reference card on a flat surface",
    minImages: 1,
    maxImages: 1,
  },
  {
    n: 9,
    slug: "parking-occupancy",
    title: "Smart Parking Occupancy",
    catalog: 7,
    tier: 2,
    status: "planned",
    what: "Reports which marked parking bays are occupied from one fixed camera.",
    pipeline: "bay ROIs (once) → edge density / MOG2 per bay → occupied/free → temporal smoothing (video)",
    input: "one frame from the fixed car-park camera (bay layout in samples/)",
    minImages: 1,
    maxImages: 1,
  },
  {
    n: 10,
    slug: "leaf-disease-classifier",
    title: "Crop Leaf-Disease Classifier",
    catalog: 13,
    tier: 3,
    status: "planned",
    what: "Diagnoses common crop leaf diseases from a phone photo, comparing a classical baseline with a transfer-learned CNN.",
    pipeline: "classical colour/texture features + kNN baseline → MobileNetV2 frozen backbone + new head → export to ONNX",
    input: "one phone photo of a crop leaf",
    minImages: 1,
    maxImages: 1,
  },
];

export const tierLabel: Record<Tier, string> = {
  1: "Tier 1 · Foundational",
  2: "Tier 2 · Intermediate",
  3: "Tier 3 · Advanced",
};

export function getProject(slug: string): Project | undefined {
  return projects.find((p) => p.slug === slug);
}
