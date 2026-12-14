import Link from "next/link";
import { projects, tierLabel } from "@/lib/projects";

const statusText = { live: "Live", "in-progress": "In progress", planned: "Planned" } as const;

export default function Home() {
  return (
    <div className="space-y-8">
      <div className="space-y-2">
        <h1 className="text-3xl font-semibold tracking-tight">Computer Vision Portfolio</h1>
        <p className="max-w-2xl text-zinc-400">
          Ten projects from CSE381/CSE5635 Computer Vision at MSA University, from classical geometry to a
          transfer-learned CNN. Pick one to upload your own image and run it live.
        </p>
      </div>
      <ul className="grid gap-4 sm:grid-cols-2">
        {projects.map((p) => (
          <li key={p.slug}>
            <Link
              href={`/p/${p.slug}`}
              className="block h-full rounded-xl border border-zinc-800 p-5 transition hover:border-zinc-600 hover:bg-zinc-900"
            >
              <div className="mb-2 flex items-center justify-between text-xs text-zinc-500">
                <span>
                  {String(p.n).padStart(2, "0")} · {tierLabel[p.tier]}
                </span>
                <span>{statusText[p.status]}</span>
              </div>
              <h2 className="font-medium">{p.title}</h2>
              <p className="mt-1 text-sm text-zinc-400">{p.what}</p>
            </Link>
          </li>
        ))}
      </ul>
    </div>
  );
}
