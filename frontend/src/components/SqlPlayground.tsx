import { useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Database,
  Play,
  Sparkles,
  XCircle,
} from "lucide-react";
import { generateComparison } from "../api";
import type {
  GenerateResponse,
  ModelGenerationComparison,
  SandboxExecutionPreview,
  SchemaSummaryItem,
} from "../types";

interface SqlPlaygroundProps {
  schemas: SchemaSummaryItem[];
}

const SELECTABLE_MODELS = [
  { key: "qlora_v2", label: "QueryForge 3B (QLoRA v2)" },
  { key: "base_3b", label: "Qwen2.5-Coder-3B (Base)" },
  { key: "frontier", label: "Frontier API (Gemini)" },
  { key: "qlora_v1", label: "QueryForge 3B (QLoRA v1)" },
];

interface DiffToken {
  text: string;
  changed: boolean;
}

function tokenizeSqlDiff(referenceSql: string, candidateSql: string): DiffToken[] {
  const refTokens = new Set(
    referenceSql
      .split(/(\s+)/)
      .map((t) => t.trim().toLowerCase())
      .filter(Boolean)
  );
  return candidateSql.split(/(\s+)/).map((part) => {
    const norm = part.trim().toLowerCase();
    if (!norm) return { text: part, changed: false };
    return { text: part, changed: !refTokens.has(norm) };
  });
}

function ResultTable({ preview }: { preview: SandboxExecutionPreview }) {
  if (!preview.success) {
    return (
      <div className="rounded-lg border border-rose-900/70 bg-rose-950/40 p-3 text-xs text-rose-200">
        <span className="font-mono font-semibold">{preview.error_category}:</span>{" "}
        {preview.error_message || "Execution failed"}
      </div>
    );
  }
  if (preview.rows.length === 0) {
    return (
      <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs text-slate-400">
        Executed cleanly in {preview.latency_ms} ms — returned 0 rows.
      </div>
    );
  }

  return (
    <div className="space-y-1.5">
      <div className="max-h-56 overflow-auto rounded-lg border border-slate-800 bg-slate-950/80">
        <table className="w-full text-left text-xs">
          <thead className="sticky top-0 bg-slate-900 text-slate-300">
            <tr>
              {preview.columns.map((col, idx) => (
                <th key={`${col}-${idx}`} className="border-b border-slate-800 px-3 py-1.5 font-mono">
                  {col}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70 font-mono text-slate-200">
            {preview.rows.map((row, rIdx) => (
              <tr key={rIdx} className="hover:bg-slate-900/60">
                {row.map((cell, cIdx) => (
                  <td key={cIdx} className="whitespace-nowrap px-3 py-1.5">
                    {cell === null ? (
                      <span className="italic text-slate-500">NULL</span>
                    ) : (
                      String(cell)
                    )}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="flex justify-between text-[11px] text-slate-400">
        <span>
          {preview.total_rows} row{preview.total_rows === 1 ? "" : "s"}
          {preview.truncated ? ` (showing first ${preview.rows.length})` : ""}
        </span>
        <span>SQLite sandbox: {preview.latency_ms} ms</span>
      </div>
    </div>
  );
}

function StatusBadge({ item }: { item: ModelGenerationComparison }) {
  if (item.gen_error) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-rose-800 bg-rose-950/80 px-2.5 py-0.5 text-xs font-medium text-rose-300">
        <XCircle className="h-3.5 w-3.5" /> Gen Error
      </span>
    );
  }
  if (item.exact_match === true) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-emerald-700 bg-emerald-950/80 px-2.5 py-0.5 text-xs font-medium text-emerald-300">
        <CheckCircle2 className="h-3.5 w-3.5" /> Exact Match
      </span>
    );
  }
  if (item.execution?.success) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-amber-700/80 bg-amber-950/70 px-2.5 py-0.5 text-xs font-medium text-amber-300">
        {item.exact_match === false ? item.error_category : "Valid SQL"}
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-rose-800 bg-rose-950/80 px-2.5 py-0.5 text-xs font-medium text-rose-300">
      <XCircle className="h-3.5 w-3.5" /> {item.error_category}
    </span>
  );
}

export function SqlPlayground({ schemas }: SqlPlaygroundProps) {
  const [selectedDb, setSelectedDb] = useState<string>(schemas[0]?.db_id ?? "");
  const [question, setQuestion] = useState<string>("");
  const [evidence, setEvidence] = useState<string>("");
  const [goldSql, setGoldSql] = useState<string | null>(null);
  const [selectedModels, setSelectedModels] = useState<string[]>([
    "qlora_v2",
    "base_3b",
    "frontier",
  ]);
  const [mode, setMode] = useState<"auto" | "replay" | "live">("auto");
  const [showDdl, setShowDdl] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<GenerateResponse | null>(null);

  const activeSchema = useMemo(
    () => schemas.find((s) => s.db_id === selectedDb) ?? schemas[0],
    [schemas, selectedDb]
  );

  useEffect(() => {
    if (!selectedDb && schemas[0]) {
      setSelectedDb(schemas[0].db_id);
    }
  }, [schemas, selectedDb]);

  useEffect(() => {
    if (activeSchema && activeSchema.sample_questions.length > 0 && !question) {
      const first = activeSchema.sample_questions[0];
      setQuestion(first.question);
      setEvidence(first.evidence);
      setGoldSql(first.gold_sql);
    }
  }, [activeSchema, question]);

  function handleDbChange(dbId: string) {
    setSelectedDb(dbId);
    setResponse(null);
    setError(null);
    const next = schemas.find((s) => s.db_id === dbId);
    const preset = next?.sample_questions[0];
    if (preset) {
      setQuestion(preset.question);
      setEvidence(preset.evidence);
      setGoldSql(preset.gold_sql);
    } else {
      setQuestion("");
      setEvidence("");
      setGoldSql(null);
    }
  }

  function handlePresetSelect(qid: string) {
    const preset = activeSchema?.sample_questions.find((q) => String(q.question_id) === qid);
    if (!preset) return;
    setQuestion(preset.question);
    setEvidence(preset.evidence);
    setGoldSql(preset.gold_sql);
    setResponse(null);
  }

  function toggleModel(key: string) {
    setSelectedModels((prev) => {
      if (prev.includes(key)) {
        return prev.length > 1 ? prev.filter((k) => k !== key) : prev;
      }
      return [...prev, key];
    });
  }

  async function handleRun(e: React.FormEvent) {
    e.preventDefault();
    if (!activeSchema || !question.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await generateComparison({
        db_id: activeSchema.db_id,
        question: question.trim(),
        evidence: evidence.trim(),
        models: selectedModels,
        mode,
        gold_sql: goldSql,
      });
      setResponse(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run comparison.");
    } finally {
      setLoading(false);
    }
  }

  const diffBaselineSql =
    response?.gold_sql ||
    response?.results.find((r) => r.model_key === "base_3b")?.sql ||
    response?.results[0]?.sql ||
    "";

  return (
    <div className="space-y-6">
      <form
        onSubmit={handleRun}
        className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-5"
      >
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Database Schema
            </label>
            <div className="relative">
              <select
                value={activeSchema?.db_id ?? ""}
                onChange={(e) => handleDbChange(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-emerald-500 focus:outline-none"
              >
                {schemas.map((s) => (
                  <option key={s.db_id} value={s.db_id}>
                    {s.db_id} ({s.table_count} tables · {s.sample_questions.length} test queries)
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="md:col-span-2">
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Load Locked Test-Set Query (or type your own below)
            </label>
            <select
              value=""
              onChange={(e) => handlePresetSelect(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-300 focus:border-emerald-500 focus:outline-none"
            >
              <option value="" disabled>
                Choose from {activeSchema?.sample_questions.length ?? 0} BIRD-SQL test questions...
              </option>
              {activeSchema?.sample_questions.map((q) => (
                <option key={String(q.question_id)} value={String(q.question_id)}>
                  [{q.difficulty}] #{q.question_id}: {q.question}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Collapsible DDL Preview */}
        {activeSchema && (
          <div className="rounded-lg border border-slate-800 bg-slate-950/60">
            <button
              type="button"
              onClick={() => setShowDdl((v) => !v)}
              className="flex w-full items-center justify-between px-3 py-2 text-xs font-medium text-slate-300 hover:text-white"
            >
              <span className="flex items-center gap-2">
                <Database className="h-3.5 w-3.5 text-emerald-400" />
                Inspect DDL &amp; Sample Rows ({activeSchema.tables.join(", ")})
              </span>
              {showDdl ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
            </button>
            {showDdl && (
              <pre className="max-h-72 overflow-auto border-t border-slate-800 p-3 text-xs leading-relaxed text-slate-300">
                {activeSchema.ddl || "No local SQLite file available to introspect DDL."}
              </pre>
            )}
          </div>
        )}

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Natural-Language Question
            </label>
            <textarea
              rows={3}
              value={question}
              onChange={(e) => {
                setQuestion(e.target.value);
                setGoldSql(null);
              }}
              placeholder="Ask a question about the selected database..."
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 focus:border-emerald-500 focus:outline-none"
            />
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Domain Evidence (optional)
            </label>
            <textarea
              rows={3}
              value={evidence}
              onChange={(e) => setEvidence(e.target.value)}
              placeholder="Optional column mapping or formula hints..."
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 focus:border-emerald-500 focus:outline-none"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4 border-t border-slate-800 pt-3">
          <div className="flex flex-wrap items-center gap-2">
            {SELECTABLE_MODELS.map((m) => {
              const active = selectedModels.includes(m.key);
              return (
                <button
                  key={m.key}
                  type="button"
                  onClick={() => toggleModel(m.key)}
                  className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                    active
                      ? "border-emerald-600 bg-emerald-950/70 text-emerald-200"
                      : "border-slate-700 bg-slate-950 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {m.label}
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-3">
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as "auto" | "replay" | "live")}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs text-slate-200"
              title="auto uses cached benchmark predictions for preset questions and live models for custom questions"
            >
              <option value="auto">Mode: Auto (Replay + Live)</option>
              <option value="replay">Mode: Replay Only</option>
              <option value="live">Mode: Live Inference</option>
            </select>

            <button
              type="submit"
              disabled={loading || !question.trim()}
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              {loading ? "Running..." : "Generate & Execute"}
            </button>
          </div>
        </div>
      </form>

      {error && (
        <div className="rounded-xl border border-rose-800 bg-rose-950/50 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      {response && (
        <div className="space-y-4">
          {response.gold_sql && (
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
              <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                <Sparkles className="h-3.5 w-3.5 text-amber-400" />
                Ground-Truth Reference SQL (used for EX comparison &amp; diff highlights)
              </div>
              <pre className="mb-3 overflow-x-auto rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs text-amber-200">
                {response.gold_sql}
              </pre>
              {response.gold_execution && <ResultTable preview={response.gold_execution} />}
            </div>
          )}

          <div
            className={`grid grid-cols-1 gap-4 ${
              response.results.length >= 2 ? "xl:grid-cols-2" : ""
            } ${response.results.length >= 3 ? "2xl:grid-cols-3" : ""}`}
          >
            {response.results.map((item) => {
              const tokens =
                diffBaselineSql && item.sql
                  ? tokenizeSqlDiff(diffBaselineSql, item.sql)
                  : [{ text: item.sql || "(empty)", changed: false }];
              return (
                <div
                  key={item.model_key}
                  className="flex flex-col justify-between space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4"
                >
                  <div className="space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h3 className="text-sm font-semibold text-white">{item.model_label}</h3>
                        <p className="text-[11px] text-slate-400">
                          {item.source} · {item.gen_latency_ms} ms gen
                        </p>
                      </div>
                      <StatusBadge item={item} />
                    </div>

                    <div className="rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-xs leading-relaxed text-slate-200">
                      {tokens.map((tok, i) =>
                        tok.changed ? (
                          <span
                            key={i}
                            className="rounded bg-amber-500/20 px-0.5 text-amber-200 underline decoration-amber-500/50"
                          >
                            {tok.text}
                          </span>
                        ) : (
                          <span key={i}>{tok.text}</span>
                        )
                      )}
                    </div>
                  </div>

                  <div>
                    {item.gen_error ? (
                      <div className="rounded-lg border border-rose-900/70 bg-rose-950/40 p-3 text-xs text-rose-200">
                        {item.gen_error}
                      </div>
                    ) : item.execution ? (
                      <ResultTable preview={item.execution} />
                    ) : (
                      <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs text-slate-400">
                        SQLite execution unavailable (no local database file).
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
