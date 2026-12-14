"use client";

import { useEffect, useState } from "react";

type State = "checking" | "online" | "offline";

export function BackendStatus() {
  const [state, setState] = useState<State>("checking");

  useEffect(() => {
    let alive = true;
    const check = () =>
      fetch("/api/cv/health", { cache: "no-store" })
        .then((r) => r.json())
        .then((b) => alive && setState(b.online ? "online" : "offline"))
        .catch(() => alive && setState("offline"));
    check();
    const id = setInterval(check, 30_000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);

  const color = state === "online" ? "bg-emerald-400" : state === "offline" ? "bg-amber-400" : "bg-zinc-500";
  const label = state === "online" ? "Backend online" : state === "offline" ? "Backend offline (showing saved results)" : "Checking backend…";
  return (
    <span className="flex items-center gap-2 text-xs text-zinc-400" title="The live demos run on a Python backend">
      <span className={`h-2 w-2 rounded-full ${color}`} />
      {label}
    </span>
  );
}
