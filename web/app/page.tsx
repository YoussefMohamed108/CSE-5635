import Link from "next/link";
import { projects, tierLabel, type Tier } from "@/lib/projects";

const statusText = { live: "Live", "in-progress": "In progress", planned: "Planned" } as const;

export default function Home() {
  return (
    <div className="space-y-8">
      <div className="space-y-2">
        <h1 className="text-3xl font-semibold tracking-tight">Computer Vision Portfolio</h1>
        <p className="max-w-2xl text-zinc-400">
          All 18 catalog projects from CSE381/CSE5635 Computer Vision at MSA University, each with a baseline
          and my own creative variations. Pick one, upload your own image and compare the variations live.
        </p>
      </div>
      {([1, 2, 3] as Tier[]).map((tier) => (
        <section key={tier} className="space-y-3">
          <h2 className="text-sm font-medium uppercase tracking-wide text-zinc-500">{tierLabel[tier]}</h2>
          <ul className="grid gap-4 sm:grid-cols-2">
            {projects
              .filter((p) => p.tier === tier)
              .map((p) => (
                <li key={p.slug}>
                  <Link
                    href={`/p/${p.slug}`}
                    className="block h-full rounded-xl border border-zinc-800 p-5 transition hover:border-zinc-600 hover:bg-zinc-900"
                  >
                    <div className="mb-2 flex items-center justify-between text-xs text-zinc-500">
                      <span>
                        #{String(p.catalog).padStart(2, "0")} · {p.variants.length} variations
                      </span>
                      <span>{statusText[p.status]}</span>
                    </div>
                    <h3 className="font-medium">{p.title}</h3>
                    <p className="mt-1 text-sm text-zinc-400">{p.what}</p>
                  </Link>
                </li>
              ))}
          </ul>
        </section>
      ))}
    </div>
  );
}
