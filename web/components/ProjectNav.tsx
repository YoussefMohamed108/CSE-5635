"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { projects } from "@/lib/projects";

const dot = { live: "bg-emerald-400", "in-progress": "bg-sky-400", planned: "bg-zinc-600" } as const;

/** Sidebar list of all ten projects (hidden on small screens; the header dropdown covers those). */
export function ProjectNav() {
  const pathname = usePathname();
  return (
    <nav aria-label="Projects" className="hidden w-64 shrink-0 border-r border-zinc-800 p-4 lg:block">
      <ol className="space-y-1">
        {projects.map((p) => {
          const active = pathname === `/p/${p.slug}`;
          return (
            <li key={p.slug}>
              <Link
                href={`/p/${p.slug}`}
                className={`flex items-center gap-2 rounded-md px-2 py-1.5 text-sm ${
                  active ? "bg-zinc-800 text-white" : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-100"
                }`}
              >
                <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${dot[p.status]}`} />
                <span className="w-5 tabular-nums text-zinc-500">{String(p.catalog).padStart(2, "0")}</span>
                <span className="truncate">{p.title}</span>
                {p.tier === 3 && <span className="ml-auto rounded bg-violet-500/20 px-1.5 text-[10px] text-violet-300">T3</span>}
              </Link>
            </li>
          );
        })}
      </ol>
    </nav>
  );
}
