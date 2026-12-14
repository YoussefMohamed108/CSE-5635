import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { ProjectDemo } from "@/components/ProjectDemo";
import { getProject, projects, tierLabel } from "@/lib/projects";

const REPO = "https://github.com/YoussefMohamed108/CSE-5635/tree/main/projects";

export function generateStaticParams() {
  return projects.map((p) => ({ slug: p.slug }));
}

export async function generateMetadata({ params }: PageProps<"/p/[slug]">): Promise<Metadata> {
  const { slug } = await params;
  return { title: getProject(slug)?.title ?? "Project" };
}

export default async function ProjectPage({ params }: PageProps<"/p/[slug]">) {
  const { slug } = await params;
  const project = getProject(slug);
  if (!project) notFound();

  const i = projects.indexOf(project);
  const prev = projects[(i + projects.length - 1) % projects.length];
  const next = projects[(i + 1) % projects.length];

  return (
    <article className="space-y-6">
      <header className="space-y-2">
        <p className="text-xs uppercase tracking-wide text-zinc-500">
          Catalog #{String(project.catalog).padStart(2, "0")} · {tierLabel[project.tier]}
        </p>
        <h1 className="text-3xl font-semibold tracking-tight">{project.title}</h1>
        <p className="max-w-3xl text-zinc-300">{project.what}</p>
        <p className="font-mono text-xs text-zinc-500">{project.pipeline}</p>
        <a
          href={`${REPO}/${project.folder}`}
          className="inline-block text-sm text-sky-400 hover:underline"
        >
          Code &amp; README on GitHub →
        </a>
      </header>

      <ProjectDemo key={project.slug} project={project} />

      <section className="space-y-3">
        <h2 className="text-lg font-semibold">Variations</h2>
        <p className="text-sm text-zinc-400">
          The first is the course baseline; the others are my own variations. Switch between them above and compare
          the outputs. The README discusses where each one wins.
        </p>
        <ul className="grid gap-3 sm:grid-cols-3">
          {project.variants.map((v, i) => (
            <li key={v.key} className="rounded-lg border border-zinc-800 p-4">
              <p className="text-xs text-zinc-500">{i === 0 ? "Baseline" : `Variation ${i}`}</p>
              <p className="font-medium">{v.label}</p>
              <p className="mt-1 text-sm text-zinc-400">{v.summary}</p>
            </li>
          ))}
        </ul>
      </section>

      <nav className="flex justify-between border-t border-zinc-800 pt-4 text-sm">
        <Link href={`/p/${prev.slug}`} className="text-zinc-400 hover:text-zinc-100">
          ← {prev.title}
        </Link>
        <Link href={`/p/${next.slug}`} className="text-zinc-400 hover:text-zinc-100">
          {next.title} →
        </Link>
      </nav>
    </article>
  );
}
