import { useEffect, useState } from "react";
import { BarChart3, TerminalSquare } from "lucide-react";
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
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-3.5">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-emerald-500/40 bg-emerald-500/15 font-mono text-sm font-bold text-emerald-300">
              QF
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-white">QueryForge</h1>
              <p className="text-xs text-slate-400">
                QLoRA Text-to-SQL Engine · Read-Only SQLite Eval Harness
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <nav className="flex rounded-lg border border-slate-800 bg-slate-900 p-1">
              <button
                type="button"
                onClick={() => setTab("dashboard")}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                  tab === "dashboard"
                    ? "bg-slate-800 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <BarChart3 className="h-3.5 w-3.5" />
                Eval Dashboard
              </button>
              <button
                type="button"
                onClick={() => setTab("playground")}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                  tab === "playground"
                    ? "bg-slate-800 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <TerminalSquare className="h-3.5 w-3.5" />
                SQL Playground
              </button>
            </nav>

            {health && (
              <span className="hidden items-center gap-1.5 rounded-full border border-emerald-800/70 bg-emerald-950/60 px-3 py-1 text-xs text-emerald-300 sm:inline-flex">
                <span className="h-2 w-2 rounded-full bg-emerald-400" />
                {health.sqlite_databases} SQLite DBs · {health.inference_mode}
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-6 py-6">
        {error ? (
          <div className="rounded-xl border border-rose-800 bg-rose-950/40 p-5 text-sm text-rose-200">
            <p className="font-semibold">Backend connection error</p>
            <p className="mt-1 text-xs text-rose-300">{error}</p>
            <p className="mt-2 font-mono text-xs text-slate-300">
              Start FastAPI with: uv run --extra backend --extra eval uvicorn backend.main:app
              --reload
            </p>
          </div>
        ) : !evalData ? (
          <div className="py-16 text-center text-sm text-slate-400">
            Loading QueryForge benchmarks and schemas...
          </div>
        ) : tab === "dashboard" ? (
          <EvalDashboard data={evalData} />
        ) : (
          <SqlPlayground schemas={schemas} />
        )}
      </main>
    </div>
  );
}
