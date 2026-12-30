import { useEffect, useState } from "react";
import { fetchEvalSummary, fetchHealth, fetchSchemas } from "./api";
import { EvalDashboard } from "./components/EvalDashboard";
import { SqlPlayground } from "./components/SqlPlayground";
import type { EvalSummaryResponse, HealthStatus, SchemaSummaryItem } from "./types";

type ActiveTab = "dashboard" | "playground";

export default function App() {
  const [tab, setTab] = useState<ActiveTab>("dashboard");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [evalData, setEvalData] = useState<EvalSummaryResponse | null>(null);
  const [schemas, setSchemas] = useState<SchemaSummaryItem[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let mounted = true;
    Promise.all([fetchHealth(), fetchEvalSummary(), fetchSchemas()])
      .then(([h, e, s]) => {
        if (!mounted) return;
        setHealth(h);
        setEvalData(e);
        setSchemas(s.schemas);
      })
      .catch((err) => {
        if (!mounted) return;
        setError(
          err instanceof Error
            ? err.message
            : "Could not reach QueryForge FastAPI backend on /api."
        );
      });
    return () => {
      mounted = false;
    };
  }, []);

  return (
    <div className="min-h-screen bg-zinc-50 text-zinc-900">
      <header className="border-b border-zinc-200 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-baseline justify-between gap-4 px-6 pt-4">
          <div className="flex flex-wrap items-baseline gap-6 pb-3">
            <div className="flex items-baseline gap-2.5">
              <h1 className="text-base font-semibold tracking-tight text-zinc-950">QueryForge</h1>
              <span className="text-xs text-zinc-500">BIRD-SQL Text-to-SQL</span>
            </div>

            <nav className="flex items-center gap-5 text-sm">
              <button
                type="button"
                onClick={() => setTab("dashboard")}
                className={`-mb-[13px] border-b-2 pb-3 font-medium transition-colors ${
                  tab === "dashboard"
                    ? "border-zinc-900 text-zinc-950"
                    : "border-transparent text-zinc-500 hover:text-zinc-800"
                }`}
              >
                Benchmarks
              </button>
              <button
                type="button"
                onClick={() => setTab("playground")}
                className={`-mb-[13px] border-b-2 pb-3 font-medium transition-colors ${
                  tab === "playground"
                    ? "border-zinc-900 text-zinc-950"
                    : "border-transparent text-zinc-500 hover:text-zinc-800"
                }`}
              >
                SQL Playground
              </button>
            </nav>
          </div>

          {health && (
            <div className="pb-3 font-mono text-xs text-zinc-500">
              {health.sqlite_databases} sqlite dbs ·{" "}
              {health.status === "static_demo"
                ? "static snapshot"
                : `mode:${health.inference_mode}`}
            </div>
          )}
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-7">
        {error ? (
          <div className="rounded-md border border-red-200 bg-red-50 p-4 text-sm text-red-900">
            <p className="font-medium">Backend unreachable</p>
            <p className="mt-1 text-xs text-red-700">{error}</p>
            <pre className="mt-2 overflow-x-auto rounded border border-red-200 bg-white px-2.5 py-1.5 text-xs text-zinc-800">
              uv run --extra eval --extra backend uvicorn backend.main:app --reload
            </pre>
          </div>
        ) : !evalData ? (
          <div className="py-12 text-sm text-zinc-500">Loading evaluation artifacts...</div>
        ) : tab === "dashboard" ? (
          <EvalDashboard data={evalData} />
        ) : (
          <SqlPlayground schemas={schemas} />
        )}
      </main>
    </div>
  );
}
