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
          Project {String(project.n).padStart(2, "0")} · {tierLabel[project.tier]} · catalog #{project.catalog}
        </p>
        <h1 className="text-3xl font-semibold tracking-tight">{project.title}</h1>
        <p className="max-w-3xl text-zinc-300">{project.what}</p>
        <p className="font-mono text-xs text-zinc-500">{project.pipeline}</p>
        <a
          href={`${REPO}/${project.slug.replaceAll("-", "_")}`}
          className="inline-block text-sm text-sky-400 hover:underline"
        >
          Code &amp; README on GitHub →
        </a>
      </header>

      <ProjectDemo key={project.slug} project={project} />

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
