"use client";

import { useState } from "react";
import type { Project } from "@/lib/projects";

type Output = { images: { label: string; src: string }[]; metrics: Record<string, unknown>; notes: string };
type Phase =
  | { kind: "idle" }
  | { kind: "running" }
  | { kind: "done"; out: Output }
  | { kind: "error"; message: string; offline?: boolean };

const UPLOAD_MAX_SIDE = 1600; // keeps each upload well under Vercel's 4.5 MB request limit

/** Downscale in the browser before upload: faster over the tunnel and within request limits. */
async function shrink(file: File): Promise<Blob> {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, UPLOAD_MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bitmap.width * scale);
  canvas.height = Math.round(bitmap.height * scale);
  canvas.getContext("2d")!.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("encode failed"))), "image/jpeg", 0.9),
  );
}

export function ProjectDemo({ project }: { project: Project }) {
  const [files, setFiles] = useState<File[]>([]);
  const options = [
    {
      key: "variant",
      label: "Variation",
      choices: project.variants.map((v) => ({ value: v.key, label: v.label })),
    },
    ...(project.options ?? []),
  ];
  const [params, setParams] = useState<Record<string, string>>(
    Object.fromEntries(options.map((o) => [o.key, o.choices[0].value])),
  );
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const multi = project.maxImages > 1;
  const enough = files.length >= project.minImages && files.length <= project.maxImages;

  async function submit() {
    setPhase({ kind: "running" });
    try {
      const form = new FormData();
      for (const f of files) form.append("files", await shrink(f), f.name.replace(/\.\w+$/, ".jpg"));
      form.append("params", JSON.stringify(params));
      const res = await fetch(`/api/cv/${project.slug}/process`, { method: "POST", body: form });
      const body = await res.json().catch(() => ({}));
      if (res.ok) return setPhase({ kind: "done", out: body as Output });
      if (res.status === 501) return setPhase({ kind: "error", message: "This project is still being built. Check back soon." });
      setPhase({ kind: "error", message: body.detail ?? `Request failed (${res.status})`, offline: body.offline });
    } catch (e) {
      setPhase({ kind: "error", message: e instanceof Error ? e.message : "Something went wrong" });
    }
  }

  return (
    <section className="space-y-6">
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-5">
        <p className="mb-3 text-sm text-zinc-400">
          Upload {multi ? `${project.minImages}–${project.maxImages} images` : "an image"}: {project.input}.
        </p>
        <div className="flex flex-wrap items-end gap-4">
          <input
            type="file"
            accept="image/*"
            multiple={multi}
            onChange={(e) => setFiles(Array.from(e.target.files ?? []))}
            className="text-sm text-zinc-300 file:mr-3 file:rounded-md file:border-0 file:bg-zinc-800 file:px-3 file:py-1.5 file:text-zinc-100 hover:file:bg-zinc-700"
          />
          {options.map((o) => (
            <label key={o.key} className="flex flex-col gap-1 text-xs text-zinc-400">
              {o.label}
              <select
                value={params[o.key]}
                onChange={(e) => setParams({ ...params, [o.key]: e.target.value })}
                className="rounded-md border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-sm text-zinc-100"
              >
                {o.choices.map((c) => (
                  <option key={c.value} value={c.value}>
                    {c.label}
                  </option>
                ))}
              </select>
            </label>
          ))}
          <button
            onClick={submit}
            disabled={!enough || phase.kind === "running"}
            className="rounded-md bg-sky-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-sky-500 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {phase.kind === "running" ? "Running…" : "Run"}
          </button>
        </div>
      </div>

      {phase.kind === "error" && (
        <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-4 text-sm text-amber-200">
          {phase.message}
          {phase.offline && project.samples?.length ? " Here are saved results from an earlier run." : ""}
        </div>
      )}

      {phase.kind === "done" && <Results out={phase.out} />}

      {phase.kind !== "done" && project.samples?.length ? (
        <div>
          <h2 className="mb-3 text-sm font-medium text-zinc-400">Example output</h2>
          <div className="grid gap-4 sm:grid-cols-2">
            {project.samples.map((src) => (
              // eslint-disable-next-line @next/next/no-img-element
              <img key={src} src={src} alt="Example output" className="w-full rounded-lg border border-zinc-800" />
            ))}
          </div>
        </div>
      ) : null}
    </section>
  );
}

function Results({ out }: { out: Output }) {
  return (
    <div className="space-y-4">
      <div className="grid gap-4 sm:grid-cols-2">
        {out.images.map((img) => (
          <figure key={img.label} className="space-y-2">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={img.src} alt={img.label} className="w-full rounded-lg border border-zinc-800" />
            <figcaption className="text-xs text-zinc-400">{img.label}</figcaption>
          </figure>
        ))}
      </div>
      {Object.keys(out.metrics).length > 0 && (
        <dl className="grid grid-cols-2 gap-x-6 gap-y-1 rounded-lg border border-zinc-800 p-4 text-sm sm:grid-cols-3">
          {Object.entries(out.metrics).map(([k, v]) => (
            <div key={k}>
              <dt className="text-xs text-zinc-500">{k.replaceAll("_", " ")}</dt>
              <dd className="font-mono text-zinc-100">{String(v)}</dd>
            </div>
          ))}
        </dl>
      )}
      {out.notes && <p className="text-sm text-zinc-400">{out.notes}</p>}
    </div>
  );
}
