import p01 from "./document-scanner";
import p02 from "./lane-detector";
import p03 from "./panorama-stitcher";
import p04 from "./coin-counter";
import p05 from "./bubble-sheet-grader";
import p06 from "./court-view";
import p07 from "./parking-occupancy";
import p08 from "./produce-sizer";
import p09 from "./id-rectifier";
import p10 from "./hdr-fusion";
import p11 from "./isp-demo";
import p12 from "./ar-guide";
import p13 from "./leaf-disease-classifier";
import p14 from "./arabic-ocr";
import p15 from "./deepfake-detector";
import p16 from "./vehicle-counter";
import p17 from "./crowd-density";
import p18 from "./medical-screening";
import type { Project, Tier } from "./types";

export type { Project, Status, Tier, Variant } from "./types";

/** All 18 catalog projects, in catalog order. */
export const projects: Project[] = [p01, p02, p03, p04, p05, p06, p07, p08, p09, p10, p11, p12, p13, p14, p15, p16, p17, p18];

export const tierLabel: Record<Tier, string> = {
  1: "Tier 1 · Foundational",
  2: "Tier 2 · Intermediate",
  3: "Tier 3 · Advanced",
};

export function getProject(slug: string): Project | undefined {
  return projects.find((p) => p.slug === slug);
}
