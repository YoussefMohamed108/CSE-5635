import type { NextRequest } from "next/server";

/**
 * Server-side proxy to the Python backend (your PC behind a tunnel, or any host).
 * The browser only ever talks to this Vercel route, so:
 *   - the backend URL and CV_API_KEY never reach the browser,
 *   - there is no CORS setup, and the ngrok browser warning page is skipped.
 *
 * Env (Vercel project settings): CV_BACKEND_URL, CV_API_KEY.
 */

const TIMEOUT_MS = 60_000;

function backendUrl(path: string[]): string | null {
  const base = process.env.CV_BACKEND_URL;
  if (!base) return null;
  const clean = path.map(encodeURIComponent).join("/");
  return new URL(clean === "health" ? "health" : `api/${clean}`, base.endsWith("/") ? base : base + "/").toString();
}

function backendHeaders(): HeadersInit {
  return {
    "x-cv-key": process.env.CV_API_KEY ?? "",
    "ngrok-skip-browser-warning": "1",
  };
}

export async function GET(_req: NextRequest, ctx: RouteContext<"/api/cv/[...path]">) {
  const { path } = await ctx.params;
  if (path.join("/") !== "health") return Response.json({ detail: "not found" }, { status: 404 });
  const url = backendUrl(path);
  if (!url) return Response.json({ online: false, reason: "CV_BACKEND_URL is not set" });
  try {
    const res = await fetch(url, { headers: backendHeaders(), signal: AbortSignal.timeout(4000), cache: "no-store" });
    if (!res.ok) return Response.json({ online: false, reason: `backend answered ${res.status}` });
    return Response.json({ online: true, ...(await res.json()) });
  } catch {
    return Response.json({ online: false, reason: "backend unreachable" });
  }
}

export async function POST(req: NextRequest, ctx: RouteContext<"/api/cv/[...path]">) {
  const { path } = await ctx.params;
  // Only "<slug>/process" is forwarded; nothing else on the PC is reachable through here.
  if (path.length !== 2 || path[1] !== "process" || !/^[a-z0-9-]+$/.test(path[0])) {
    return Response.json({ detail: "not found" }, { status: 404 });
  }
  const url = backendUrl(path);
  if (!url) return Response.json({ detail: "Backend is not configured", offline: true }, { status: 503 });
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: backendHeaders(),
      body: await req.formData(),
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
    const body = await res.text();
    return new Response(body, {
      status: res.status,
      headers: { "content-type": res.headers.get("content-type") ?? "application/json" },
    });
  } catch {
    return Response.json({ detail: "Backend is offline right now", offline: true }, { status: 503 });
  }
}
