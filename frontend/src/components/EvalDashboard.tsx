import type { EvalSummaryResponse, ModelEvalCard } from "../types";

interface EvalDashboardProps {
  data: EvalSummaryResponse;
}

const SERIES_BAR: Record<string, string> = {
  base_3b: "bg-zinc-500",
  qlora_v1: "bg-blue-600",
  qlora_v2: "bg-teal-600",
  frontier: "bg-amber-600",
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
      {/* Compact Headline Strip */}
      <div className="grid grid-cols-2 divide-y divide-zinc-200 rounded-md border border-zinc-200 bg-white sm:grid-cols-4 sm:divide-x sm:divide-y-0">
        <div className="p-4">
          <div className="text-xs text-zinc-500">QLoRA v2 Execution Acc.</div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-xl font-semibold tabular-nums text-zinc-950">
              {v2 ? pct(v2.execution_accuracy) : "—"}
            </span>
            {exDeltaVsBase !== null && (
              <span className="font-mono text-xs text-teal-700">+{exDeltaVsBase} pts</span>
            )}
          </div>
          <div className="mt-0.5 text-xs text-zinc-500">
            {v2 ? `${v2.exact_matches}/${v2.total_queries} locked test queries` : ""}
          </div>
        </div>

        <div className="p-4">
          <div className="text-xs text-zinc-500">Valid SQL Rate</div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-xl font-semibold tabular-nums text-zinc-950">
              {v2 ? pct(v2.valid_sql_rate) : "—"}
            </span>
            {validDeltaVsBase !== null && (
              <span className="font-mono text-xs text-teal-700">+{validDeltaVsBase} pts</span>
            )}
          </div>
          <div className="mt-0.5 text-xs text-zinc-500">
            {base && v2
              ? `no_such_column: ${base.error_breakdown.no_such_column ?? 0} → ${v2.error_breakdown.no_such_column ?? 0}`
              : ""}
          </div>
        </div>

        <div className="p-4">
          <div className="text-xs text-zinc-500">JOIN Failure Reduction</div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-xl font-semibold tabular-nums text-zinc-950">
              {v1Modes.wrong_or_missing_join ?? 0} → {v2Modes.wrong_or_missing_join ?? 0}
            </span>
            {errorAnalyses.v2?.regression_vs_baseline && (
              <span className="font-mono text-xs text-zinc-600">
                +{errorAnalyses.v2.regression_vs_baseline.net_gain} net
              </span>
            )}
          </div>
          <div className="mt-0.5 text-xs text-zinc-500">v1 → v2 targeted data mix</div>
        </div>

        <div className="p-4">
          <div className="text-xs text-zinc-500">Cost / 1K Queries</div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-xl font-semibold tabular-nums text-zinc-950">$0.00</span>
            <span className="font-mono text-xs text-zinc-500">
              vs {frontier ? `$${frontier.est_cost_per_1k_queries_usd.toFixed(2)}` : "API"}
            </span>
          </div>
          <div className="mt-0.5 text-xs text-zinc-500">3B base + LoRA adapter</div>
        </div>
      </div>

      {/* Main Comparison Table */}
      <section className="overflow-hidden rounded-md border border-zinc-200 bg-white">
        <div className="border-b border-zinc-200 px-4 py-3">
          <h2 className="text-sm font-semibold text-zinc-950">Model Comparison</h2>
          <p className="text-xs text-zinc-500">
            Read-only SQLite sandbox execution (3 s timeout) on 300 held-out BIRD-SQL queries
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-zinc-200 bg-zinc-50 text-zinc-600">
                <th className="px-4 py-2.5 font-medium">Model</th>
                <th className="px-4 py-2.5 text-right font-medium">Execution Acc.</th>
                <th className="px-4 py-2.5 text-right font-medium">Valid SQL</th>
                <th className="px-4 py-2.5 text-right font-medium">p50 Latency</th>
                <th className="px-4 py-2.5 text-right font-medium">p95 Latency</th>
                <th className="px-4 py-2.5 text-right font-medium">Est. Cost / 1K</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-100 tabular-nums">
              {models.map((m) => (
                <tr key={m.key} className="hover:bg-zinc-50/70">
                  <td className="px-4 py-2.5 font-medium text-zinc-900">
                    <span className="inline-flex items-center gap-2">
                      <span
                        className={`inline-block h-2 w-2 rounded-[1px] ${
                          SERIES_BAR[m.key] ?? "bg-zinc-400"
                        }`}
                      />
                      {m.label}
                    </span>
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono text-zinc-900">
                    {pct(m.execution_accuracy)}{" "}
                    <span className="text-zinc-500">
                      ({m.exact_matches}/{m.total_queries})
                    </span>
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono text-zinc-700">
                    {pct(m.valid_sql_rate)}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono text-zinc-700">
                    {Math.round(m.p50_latency_ms)} ms
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono text-zinc-700">
                    {Math.round(m.p95_latency_ms)} ms
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono text-zinc-700">
                    ${m.est_cost_per_1k_queries_usd.toFixed(2)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Two-column Charts: Execution & Latency + Difficulty */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="rounded-md border border-zinc-200 bg-white p-4">
          <div className="mb-4">
            <h2 className="text-sm font-semibold text-zinc-950">
              Accuracy &amp; Syntax Validity
            </h2>
            <p className="text-xs text-zinc-500">
              Solid bar shows exact result-set match (EX); thin bar shows executable SQL rate
            </p>
          </div>

          <div className="space-y-3.5">
            {models.map((m) => {
              const barColor = SERIES_BAR[m.key] ?? "bg-zinc-500";
              return (
                <div key={m.key} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-zinc-800">{m.label}</span>
                    <span className="font-mono tabular-nums text-zinc-600">
                      EX {pct(m.execution_accuracy)} · Valid {pct(m.valid_sql_rate)}
                    </span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-[2px] bg-zinc-100">
                    <div
                      className={`h-full ${barColor}`}
                      style={{ width: `${Math.min(100, m.execution_accuracy * 100)}%` }}
                    />
                  </div>
                  <div className="h-1 w-full overflow-hidden rounded-[2px] bg-zinc-100">
                    <div
                      className="h-full bg-zinc-400"
                      style={{ width: `${Math.min(100, m.valid_sql_rate * 100)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        <section className="rounded-md border border-zinc-200 bg-white p-4">
          <div className="mb-4">
            <h2 className="text-sm font-semibold text-zinc-950">
              Latency &amp; Query Difficulty
            </h2>
            <p className="text-xs text-zinc-500">
              p95 generation time (relative) and EX breakdown by BIRD difficulty tier
            </p>
          </div>

          <div className="space-y-2.5">
            {models.map((m) => {
              const barColor = SERIES_BAR[m.key] ?? "bg-zinc-500";
              return (
                <div key={m.key} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-zinc-800">{m.label}</span>
                    <span className="font-mono tabular-nums text-zinc-600">
                      p50 {Math.round(m.p50_latency_ms)} ms · p95 {Math.round(m.p95_latency_ms)} ms
                    </span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-[2px] bg-zinc-100">
                    <div
                      className={`h-full ${barColor} opacity-80`}
                      style={{ width: `${Math.min(100, (m.p95_latency_ms / maxLatency) * 100)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <div className="mt-5 overflow-x-auto border-t border-zinc-200 pt-3">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-zinc-200 text-zinc-500">
                  <th className="pb-1.5 font-medium">Model</th>
                  <th className="pb-1.5 text-right font-medium">Simple (182)</th>
                  <th className="pb-1.5 text-right font-medium">Moderate (89)</th>
                  <th className="pb-1.5 text-right font-medium">Challenging (29)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100 font-mono tabular-nums">
                {models.map((m) => (
                  <tr key={m.key}>
                    <td className="py-1.5 font-sans font-medium text-zinc-800">{m.label}</td>
                    <td className="py-1.5 text-right text-zinc-700">
                      {m.by_difficulty.simple
                        ? `${(m.by_difficulty.simple.execution_accuracy * 100).toFixed(1)}%`
                        : "—"}
                    </td>
                    <td className="py-1.5 text-right text-zinc-700">
                      {m.by_difficulty.moderate
                        ? `${(m.by_difficulty.moderate.execution_accuracy * 100).toFixed(1)}%`
                        : "—"}
                    </td>
                    <td className="py-1.5 text-right text-zinc-700">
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
        <section className="rounded-md border border-zinc-200 bg-white p-4 lg:col-span-2">
          <div className="mb-4">
            <h2 className="text-sm font-semibold text-zinc-950">
              Failure-Mode Shift (v1 → v2)
            </h2>
            <p className="text-xs text-zinc-500">
              AST + execution failure taxonomy across incorrect queries
            </p>
          </div>

          {allModes.length === 0 ? (
            <p className="text-xs text-zinc-500">No error-analysis artifacts found.</p>
          ) : (
            <div className="space-y-3">
              {allModes.map((mode) => {
                const c1 = v1Modes[mode] ?? 0;
                const c2 = v2Modes[mode] ?? 0;
                const diff = c2 - c1;
                return (
                  <div key={mode} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-mono text-zinc-700">{mode}</span>
                      <span className="font-mono tabular-nums text-zinc-600">
                        {c1} → <span className="font-semibold text-zinc-950">{c2}</span>{" "}
                        {diff !== 0 && (
                          <span className={diff < 0 ? "text-teal-700" : "text-red-700"}>
                            ({diff > 0 ? `+${diff}` : diff})
                          </span>
                        )}
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-1.5">
                      <div className="h-1.5 overflow-hidden rounded-[2px] bg-zinc-100">
                        <div
                          className="h-full bg-blue-600/80"
                          style={{ width: `${(c1 / maxModeCount) * 100}%` }}
                        />
                      </div>
                      <div className="h-1.5 overflow-hidden rounded-[2px] bg-zinc-100">
                        <div
                          className="h-full bg-teal-600"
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

        <section className="overflow-hidden rounded-md border border-zinc-200 bg-white lg:col-span-3">
          <div className="border-b border-zinc-200 px-4 py-3">
            <h2 className="text-sm font-semibold text-zinc-950">
              Per-Database Accuracy (11 Held-Out DBs)
            </h2>
            <p className="text-xs text-zinc-500">
              Zero schema overlap with training or validation splits
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-zinc-200 bg-zinc-50 text-zinc-600">
                  <th className="px-4 py-2 font-medium">Database</th>
                  {models.map((m) => (
                    <th key={m.key} className="px-3 py-2 text-right font-medium">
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
              <tbody className="divide-y divide-zinc-100 font-mono tabular-nums">
                {dbList.map((db) => (
                  <tr key={db} className="hover:bg-zinc-50">
                    <td className="px-4 py-1.5 text-zinc-800">{db}</td>
                    {models.map((m) => {
                      const stat = m.by_database[db];
                      return (
                        <td key={m.key} className="px-3 py-1.5 text-right text-zinc-700">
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
