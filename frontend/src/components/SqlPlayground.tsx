import { useEffect, useMemo, useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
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
      <div className="rounded border border-red-200 bg-red-50 p-2.5 text-xs text-red-800">
        <span className="font-mono font-semibold">{preview.error_category}:</span>{" "}
        {preview.error_message || "Execution failed"}
      </div>
    );
  }
  if (preview.rows.length === 0) {
    return (
      <div className="rounded border border-zinc-200 bg-zinc-50 p-2.5 text-xs text-zinc-600">
        Executed cleanly in {preview.latency_ms} ms — 0 rows returned.
      </div>
    );
  }

  return (
    <div className="space-y-1">
      <div className="max-h-56 overflow-auto rounded border border-zinc-200 bg-white">
        <table className="w-full text-left text-xs">
          <thead className="sticky top-0 bg-zinc-100 text-zinc-700">
            <tr>
              {preview.columns.map((col, idx) => (
                <th
                  key={`${col}-${idx}`}
                  className="border-b border-zinc-200 px-2.5 py-1.5 font-mono font-medium"
                >
                  {col}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-100 font-mono text-zinc-800">
            {preview.rows.map((row, rIdx) => (
              <tr key={rIdx} className="hover:bg-zinc-50">
                {row.map((cell, cIdx) => (
                  <td key={cIdx} className="whitespace-nowrap px-2.5 py-1">
                    {cell === null ? (
                      <span className="italic text-zinc-400">NULL</span>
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
      <div className="flex justify-between font-mono text-[11px] text-zinc-500">
        <span>
          {preview.total_rows} row{preview.total_rows === 1 ? "" : "s"}
          {preview.truncated ? ` (first ${preview.rows.length} shown)` : ""}
        </span>
        <span>{preview.latency_ms} ms</span>
      </div>
    </div>
  );
}

function StatusTag({ item }: { item: ModelGenerationComparison }) {
  if (item.gen_error) {
    return (
      <span className="rounded border border-red-200 bg-red-50 px-2 py-0.5 font-mono text-[11px] font-medium text-red-700">
        gen_error
      </span>
    );
  }
  if (item.exact_match === true) {
    return (
      <span className="rounded border border-teal-200 bg-teal-50 px-2 py-0.5 font-mono text-[11px] font-medium text-teal-800">
        exact_match
      </span>
    );
  }
  if (item.execution?.success) {
    return (
      <span className="rounded border border-amber-200 bg-amber-50 px-2 py-0.5 font-mono text-[11px] font-medium text-amber-800">
        {item.exact_match === false ? item.error_category : "valid_sql"}
      </span>
    );
  }
  return (
    <span className="rounded border border-red-200 bg-red-50 px-2 py-0.5 font-mono text-[11px] font-medium text-red-700">
      {item.error_category}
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
        className="space-y-4 rounded-md border border-zinc-200 bg-white p-4"
      >
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <div>
            <label className="mb-1 block text-xs font-medium text-zinc-700">Database</label>
            <select
              value={activeSchema?.db_id ?? ""}
              onChange={(e) => handleDbChange(e.target.value)}
              className="w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm text-zinc-900 focus:border-zinc-900 focus:outline-none"
            >
              {schemas.map((s) => (
                <option key={s.db_id} value={s.db_id}>
                  {s.db_id} ({s.table_count} tables · {s.sample_questions.length} test queries)
                </option>
              ))}
            </select>
          </div>

          <div className="md:col-span-2">
            <label className="mb-1 block text-xs font-medium text-zinc-700">
              Test-Set Query Preset
            </label>
            <select
              value=""
              onChange={(e) => handlePresetSelect(e.target.value)}
              className="w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm text-zinc-700 focus:border-zinc-900 focus:outline-none"
            >
              <option value="" disabled>
                Select from {activeSchema?.sample_questions.length ?? 0} locked BIRD test queries...
              </option>
              {activeSchema?.sample_questions.map((q) => (
                <option key={String(q.question_id)} value={String(q.question_id)}>
                  [{q.difficulty}] #{q.question_id}: {q.question}
                </option>
              ))}
            </select>
          </div>
        </div>

        {activeSchema && (
          <div className="rounded border border-zinc-200 bg-zinc-50">
            <button
              type="button"
              onClick={() => setShowDdl((v) => !v)}
              className="flex w-full items-center justify-between px-3 py-2 text-xs text-zinc-700 hover:text-zinc-950"
            >
              <span className="font-mono">
                Schema DDL ({activeSchema.tables.join(", ")})
              </span>
              {showDdl ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
            </button>
            {showDdl && (
              <pre className="max-h-72 overflow-auto border-t border-zinc-200 bg-white p-3 text-xs leading-relaxed text-zinc-800">
                {activeSchema.ddl || "No local SQLite file available to introspect DDL."}
              </pre>
            )}
          </div>
        )}

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div>
            <label className="mb-1 block text-xs font-medium text-zinc-700">Question</label>
            <textarea
              rows={3}
              value={question}
              onChange={(e) => {
                setQuestion(e.target.value);
                setGoldSql(null);
              }}
              placeholder="Ask a question about the selected database..."
              className="w-full rounded border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 placeholder-zinc-400 focus:border-zinc-900 focus:outline-none"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-zinc-700">
              Evidence / Hints (optional)
            </label>
            <textarea
              rows={3}
              value={evidence}
              onChange={(e) => setEvidence(e.target.value)}
              placeholder="Optional column mapping or calculation notes..."
              className="w-full rounded border border-zinc-300 bg-white px-3 py-2 text-sm text-zinc-900 placeholder-zinc-400 focus:border-zinc-900 focus:outline-none"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-zinc-200 pt-3">
          <div className="flex flex-wrap items-center gap-1.5">
            {SELECTABLE_MODELS.map((m) => {
              const active = selectedModels.includes(m.key);
              return (
                <button
                  key={m.key}
                  type="button"
                  onClick={() => toggleModel(m.key)}
                  className={`rounded border px-2.5 py-1 text-xs font-medium transition-colors ${
                    active
                      ? "border-zinc-900 bg-zinc-900 text-white"
                      : "border-zinc-300 bg-white text-zinc-600 hover:border-zinc-400 hover:text-zinc-900"
                  }`}
                >
                  {m.label}
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-2.5">
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as "auto" | "replay" | "live")}
              className="rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-xs text-zinc-700"
              title="auto uses cached benchmark predictions for preset questions and live models for custom questions"
            >
              <option value="auto">Mode: Auto (Replay + Live)</option>
              <option value="replay">Mode: Replay Only</option>
              <option value="live">Mode: Live Inference</option>
            </select>

            <button
              type="submit"
              disabled={loading || !question.trim()}
              className="rounded bg-zinc-900 px-3.5 py-1.5 text-xs font-medium text-white transition-colors hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? "Running..." : "Run Query"}
            </button>
          </div>
        </div>
      </form>

      {error && (
        <div className="rounded-md border border-red-200 bg-red-50 p-3.5 text-xs text-red-800">
          {error}
        </div>
      )}

      {response && (
        <div className="space-y-4">
          {response.gold_sql && (
            <div className="rounded-md border border-zinc-200 bg-white p-4">
              <div className="mb-2 text-xs font-medium text-zinc-700">
                Reference Gold SQL (EX baseline &amp; token diff)
              </div>
              <pre className="mb-3 overflow-x-auto rounded border border-zinc-200 bg-zinc-50 p-2.5 text-xs text-zinc-900">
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
                  className="flex flex-col justify-between space-y-3 rounded-md border border-zinc-200 bg-white p-4"
                >
                  <div className="space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h3 className="text-sm font-semibold text-zinc-950">{item.model_label}</h3>
                        <p className="font-mono text-[11px] text-zinc-500">
                          {item.source} · {item.gen_latency_ms} ms
                        </p>
                      </div>
                      <StatusTag item={item} />
                    </div>

                    <div className="overflow-x-auto rounded border border-zinc-200 bg-zinc-50 p-2.5 font-mono text-xs leading-relaxed text-zinc-900">
                      {tokens.map((tok, i) =>
                        tok.changed ? (
                          <mark
                            key={i}
                            className="rounded-[2px] bg-amber-100 px-0.5 text-amber-950"
                          >
                            {tok.text}
                          </mark>
                        ) : (
                          <span key={i}>{tok.text}</span>
                        )
                      )}
                    </div>
                  </div>

                  <div>
                    {item.gen_error ? (
                      <div className="rounded border border-red-200 bg-red-50 p-2.5 text-xs text-red-800">
                        {item.gen_error}
                      </div>
                    ) : item.execution ? (
                      <ResultTable preview={item.execution} />
                    ) : (
                      <div className="rounded border border-zinc-200 bg-zinc-50 p-2.5 text-xs text-zinc-500">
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
