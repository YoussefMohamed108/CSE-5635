export type Tier = 1 | 2 | 3;
export type Status = "live" | "in-progress" | "planned";

export interface Variant {
  key: string; // sent to the backend as params.variant
  label: string;
  summary: string; // one line: what this variation changes
}

export interface Project {
  catalog: number; // number in the course project catalog (1–18)
  slug: string; // URL + API slug
  folder: string; // folder under projects/
  title: string;
  tier: Tier;
  status: Status;
  what: string;
  pipeline: string;
  input: string;
  minImages: number;
  maxImages: number;
  /** First entry is the baseline; the rest are the creative variations. */
  variants: Variant[];
  /** Extra dropdowns sent to the backend as params. */
  options?: { key: string; label: string; choices: { value: string; label: string }[] }[];
  /** Saved example outputs in web/public, shown when the backend is offline. */
  samples?: string[];
}
