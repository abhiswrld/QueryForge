import { Activity, AlertTriangle, CheckCircle2, DollarSign, Gauge, TrendingUp } from "lucide-react";
import type { EvalSummaryResponse, ModelEvalCard } from "../types";

interface EvalDashboardProps {
  data: EvalSummaryResponse;
}

const MODEL_COLORS: Record<string, { bar: string; badge: string; accent: string }> = {
  base_3b: {
    bar: "bg-slate-400",
    badge: "bg-slate-800 text-slate-200 border-slate-700",
    accent: "text-slate-300",
  },
  qlora_v1: {
    bar: "bg-sky-400",
    badge: "bg-sky-950/70 text-sky-300 border-sky-800/70",
    accent: "text-sky-300",
  },
  qlora_v2: {
    bar: "bg-emerald-400",
    badge: "bg-emerald-950/70 text-emerald-300 border-emerald-700/80",
    accent: "text-emerald-300",
  },
  frontier: {
    bar: "bg-amber-400",
    badge: "bg-amber-950/60 text-amber-300 border-amber-800/70",
    accent: "text-amber-300",
  },
};

function pct(val: number): string {
  return `${(val * 100).toFixed(2)}%`;
}

function getModel(models: ModelEvalCard[], key: string): ModelEvalCard | undefined {
  return models.find((m) => m.key === key);
}

export function EvalDashboard({ data }: EvalDashboardProps) {
  const { models, error_analyses: errorAnalyses } = data;
  const base = getModel(models, "base_3b");
  const v2 = getModel(models, "qlora_v2");
  const frontier = getModel(models, "frontier");

  const exDeltaVsBase =
    base && v2 ? ((v2.execution_accuracy - base.execution_accuracy) * 100).toFixed(2) : null;
  const validDeltaVsBase =
    base && v2 ? ((v2.valid_sql_rate - base.valid_sql_rate) * 100).toFixed(2) : null;

  const maxLatency = Math.max(...models.map((m) => m.p95_latency_ms), 1);

  const v1Modes = errorAnalyses.v1?.failure_modes ?? {};
  const v2Modes = errorAnalyses.v2?.failure_modes ?? {};
  const allModes = Array.from(new Set([...Object.keys(v1Modes), ...Object.keys(v2Modes)])).sort(
    (a, b) => (v1Modes[b] ?? 0) + (v2Modes[b] ?? 0) - ((v1Modes[a] ?? 0) + (v2Modes[a] ?? 0))
  );
  const maxModeCount = Math.max(
    ...allModes.flatMap((m) => [v1Modes[m] ?? 0, v2Modes[m] ?? 0]),
    1
  );

  const dbList = Array.from(
    new Set(models.flatMap((m) => Object.keys(m.by_database)))
  ).sort();

  return (
    <div className="space-y-6">
      {/* KPI Strip */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-400">
            <span>QLoRA v2 Execution Acc.</span>
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-semibold tabular-nums text-white">
              {v2 ? pct(v2.execution_accuracy) : "—"}
            </span>
            {exDeltaVsBase !== null && (
              <span className="rounded-full bg-emerald-950/80 px-2 py-0.5 text-xs font-medium text-emerald-300">
                +{exDeltaVsBase} pts vs Base
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-slate-400">
            {v2 ? `${v2.exact_matches}/${v2.total_queries} locked BIRD-SQL test queries` : ""}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-400">
            <span>Valid SQL Rate</span>
            <Activity className="h-4 w-4 text-sky-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-semibold tabular-nums text-white">
              {v2 ? pct(v2.valid_sql_rate) : "—"}
            </span>
            {validDeltaVsBase !== null && (
              <span className="rounded-full bg-sky-950/80 px-2 py-0.5 text-xs font-medium text-sky-300">
                +{validDeltaVsBase} pts vs Base
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-slate-400">
            {base && v2
              ? `Schema hallucinations: ${base.error_breakdown.no_such_column ?? 0} → ${v2.error_breakdown.no_such_column ?? 0}`
              : ""}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-400">
            <span>Phase 4 JOIN Error Drop</span>
            <TrendingUp className="h-4 w-4 text-violet-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-semibold tabular-nums text-white">
              {v1Modes.wrong_or_missing_join ?? 0} → {v2Modes.wrong_or_missing_join ?? 0}
            </span>
            {errorAnalyses.v2?.regression_vs_baseline && (
              <span className="rounded-full bg-violet-950/80 px-2 py-0.5 text-xs font-medium text-violet-300">
                +{errorAnalyses.v2.regression_vs_baseline.net_gain} net vs Base
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Multi-join &amp; complex training upweighting (v1 → v2)
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-400">
            <span>Inference Cost / 1K</span>
            <DollarSign className="h-4 w-4 text-amber-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-semibold tabular-nums text-white">$0.00</span>
            <span className="text-xs text-slate-400">
              vs {frontier ? `$${frontier.est_cost_per_1k_queries_usd.toFixed(2)} Frontier` : "API"}
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Local Apple MPS / single T4 serving (120 MB LoRA)
          </p>
        </div>
      </div>

      {/* Charts Row: EX & Valid SQL + Latency & Difficulty */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Accuracy & Valid SQL Chart */}
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h2 className="text-base font-semibold text-white">
                Execution Accuracy (EX) &amp; Valid SQL Rate
              </h2>
              <p className="text-xs text-slate-400">
                Evaluated in read-only SQLite sandbox across 300 locked BIRD-SQL test queries
              </p>
            </div>
          </div>

          <div className="space-y-4">
            {models.map((m) => {
              const style = MODEL_COLORS[m.key] ?? MODEL_COLORS.base_3b;
              return (
                <div key={m.key} className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-200">{m.label}</span>
                    <div className="flex items-center gap-3 tabular-nums">
                      <span className={style.accent}>
                        EX {pct(m.execution_accuracy)} ({m.exact_matches})
                      </span>
                      <span className="text-slate-400">Valid {pct(m.valid_sql_rate)}</span>
                    </div>
                  </div>
                  <div className="space-y-1">
                    <div className="h-3 w-full overflow-hidden rounded-full bg-slate-800">
                      <div
                        className={`h-full rounded-full ${style.bar} transition-all duration-500`}
                        style={{ width: `${Math.min(100, m.execution_accuracy * 100)}%` }}
                      />
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800/70">
                      <div
                        className="h-full rounded-full bg-slate-500/70 transition-all duration-500"
                        style={{ width: `${Math.min(100, m.valid_sql_rate * 100)}%` }}
                      />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
          <div className="mt-4 flex items-center gap-4 border-t border-slate-800 pt-3 text-xs text-slate-400">
            <span className="flex items-center gap-1.5">
              <span className="inline-block h-2.5 w-2.5 rounded-full bg-emerald-400" /> Top bar:
              Execution Accuracy (EX)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="inline-block h-1.5 w-3 rounded-full bg-slate-500" /> Bottom bar:
              Valid SQL Rate
            </span>
          </div>
        </section>

        {/* Latency & Difficulty Comparison */}
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h2 className="text-base font-semibold text-white">
                Latency (p50 / p95) &amp; Difficulty Breakdown
              </h2>
              <p className="text-xs text-slate-400">
                End-to-end generation latency + EX accuracy across Simple / Moderate / Challenging
              </p>
            </div>
            <Gauge className="h-4 w-4 text-slate-400" />
          </div>

          <div className="space-y-3">
            {models.map((m) => {
              const style = MODEL_COLORS[m.key] ?? MODEL_COLORS.base_3b;
              return (
                <div key={m.key} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-200">{m.label}</span>
                    <span className="tabular-nums text-slate-300">
                      p50 {Math.round(m.p50_latency_ms)} ms · p95 {Math.round(m.p95_latency_ms)} ms
                    </span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full rounded-full ${style.bar} opacity-80`}
                      style={{ width: `${Math.min(100, (m.p95_latency_ms / maxLatency) * 100)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <div className="mt-5 overflow-x-auto border-t border-slate-800 pt-4">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="pb-2 font-medium">Model</th>
                  <th className="pb-2 text-right font-medium">Simple (182)</th>
                  <th className="pb-2 text-right font-medium">Moderate (89)</th>
                  <th className="pb-2 text-right font-medium">Challenging (29)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 tabular-nums">
                {models.map((m) => (
                  <tr key={m.key}>
                    <td className="py-2 font-medium text-slate-200">{m.label}</td>
                    <td className="py-2 text-right text-slate-300">
                      {m.by_difficulty.simple
                        ? `${(m.by_difficulty.simple.execution_accuracy * 100).toFixed(1)}%`
                        : "—"}
                    </td>
                    <td className="py-2 text-right text-slate-300">
                      {m.by_difficulty.moderate
                        ? `${(m.by_difficulty.moderate.execution_accuracy * 100).toFixed(1)}%`
                        : "—"}
                    </td>
                    <td className="py-2 text-right text-slate-300">
                      {m.by_difficulty.challenging
                        ? `${(m.by_difficulty.challenging.execution_accuracy * 100).toFixed(1)}%`
                        : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* Phase 4 Error Analysis & Per-Database EX Table */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-5">
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 lg:col-span-2">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h2 className="text-base font-semibold text-white">
                Phase 4 Failure-Mode Shift (v1 → v2)
              </h2>
              <p className="text-xs text-slate-400">
                Static AST + execution failure taxonomy across remaining misses
              </p>
            </div>
            <AlertTriangle className="h-4 w-4 text-amber-400" />
          </div>

          {allModes.length === 0 ? (
            <p className="text-xs text-slate-400">No error-analysis artifacts found.</p>
          ) : (
            <div className="space-y-3">
              {allModes.map((mode) => {
                const c1 = v1Modes[mode] ?? 0;
                const c2 = v2Modes[mode] ?? 0;
                const diff = c2 - c1;
                return (
                  <div key={mode} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-mono text-slate-300">{mode}</span>
                      <span className="tabular-nums text-slate-300">
                        {c1} → <strong className="text-white">{c2}</strong>{" "}
                        {diff !== 0 && (
                          <span className={diff < 0 ? "text-emerald-400" : "text-rose-400"}>
                            ({diff > 0 ? `+${diff}` : diff})
                          </span>
                        )}
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-1.5">
                      <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                        <div
                          className="h-full rounded-full bg-sky-400/70"
                          style={{ width: `${(c1 / maxModeCount) * 100}%` }}
                        />
                      </div>
                      <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                        <div
                          className="h-full rounded-full bg-emerald-400"
                          style={{ width: `${(c2 / maxModeCount) * 100}%` }}
                        />
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 lg:col-span-3">
          <div className="mb-3">
            <h2 className="text-base font-semibold text-white">
              Per-Database Execution Accuracy (11 Held-Out BIRD DBs)
            </h2>
            <p className="text-xs text-slate-400">
              Zero database overlap between training/validation and this 300-query test set
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="pb-2 font-medium">Database</th>
                  {models.map((m) => (
                    <th key={m.key} className="pb-2 text-right font-medium">
                      {m.key === "base_3b"
                        ? "Base 3B"
                        : m.key === "qlora_v1"
                          ? "QLoRA v1"
                          : m.key === "qlora_v2"
                            ? "QLoRA v2"
                            : "Frontier"}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 tabular-nums">
                {dbList.map((db) => (
                  <tr key={db} className="hover:bg-slate-800/40">
                    <td className="py-1.5 font-mono text-slate-200">{db}</td>
                    {models.map((m) => {
                      const stat = m.by_database[db];
                      return (
                        <td key={m.key} className="py-1.5 text-right text-slate-300">
                          {stat
                            ? `${(stat.execution_accuracy * 100).toFixed(0)}% (${stat.exact_matches}/${stat.count})`
                            : "—"}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
}
