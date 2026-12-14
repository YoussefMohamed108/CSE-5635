"use client";

import { usePathname, useRouter } from "next/navigation";
import { projects } from "@/lib/projects";

/** The switch between projects: a dropdown in the header that works on every page. */
export function ProjectSwitcher() {
  const router = useRouter();
  const pathname = usePathname();
  const current = pathname.startsWith("/p/") ? pathname.split("/")[2] : "";

  return (
    <label className="flex items-center gap-2 text-sm">
      <span className="sr-only">Switch project</span>
      <select
        value={current}
        onChange={(e) => router.push(e.target.value ? `/p/${e.target.value}` : "/")}
        className="max-w-[16rem] rounded-md border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-zinc-100 focus:outline-none focus:ring-2 focus:ring-sky-500"
      >
        <option value="">All projects</option>
        {projects.map((p) => (
          <option key={p.slug} value={p.slug}>
            {String(p.catalog).padStart(2, "0")} · {p.title}
            {p.status === "planned" ? " (soon)" : ""}
          </option>
        ))}
      </select>
    </label>
  );
}
