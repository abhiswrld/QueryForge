export interface HealthStatus {
  status: string;
  inference_mode: "auto" | "replay" | "live";
  databases_available: number;
  sqlite_databases: number;
  loaded_models: string[];
}

export interface DifficultyMetrics {
  count: number;
  exact_matches: number;
  valid_sql_count: number;
  execution_accuracy: number;
  valid_sql_rate: number;
}

export interface DatabaseMetrics {
  count: number;
  exact_matches: number;
  execution_accuracy: number;
  valid_sql_rate: number;
}

export interface ModelEvalCard {
  key: string;
  label: string;
  run_name: string;
  model_name: string;
  runner: string;
  adapter_path: string | null;
  total_queries: number;
  exact_matches: number;
  valid_sql_count: number;
  execution_accuracy: number;
  valid_sql_rate: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  mean_latency_ms: number;
  est_cost_per_1k_queries_usd: number;
  by_difficulty: Record<string, DifficultyMetrics>;
  error_breakdown: Record<string, number>;
  by_database: Record<string, DatabaseMetrics>;
}

export interface RegressionSummary {
  baseline_run: string;
  candidate_run: string;
  fixed_count: number;
  regressed_count: number;
  both_passed: number;
  both_failed: number;
  net_gain: number;
  regressed_by_db: Record<string, number>;
  regressed_by_difficulty: Record<string, number>;
}

export interface ErrorAnalysisReport {
  candidate_run: string;
  total_queries: number;
  exact_matches: number;
  total_failures: number;
  failure_modes: Record<string, number>;
  failures_by_db: Record<string, number>;
  failures_by_difficulty: Record<string, number>;
  regression_vs_baseline: RegressionSummary | null;
}

export interface EvalSummaryResponse {
  models: ModelEvalCard[];
  error_analyses: Record<string, ErrorAnalysisReport>;
}

export interface SampleQuestionItem {
  question_id: number | string;
  difficulty: string;
  question: string;
  evidence: string;
  gold_sql: string;
}

export interface SchemaSummaryItem {
  db_id: string;
  has_sqlite: boolean;
  table_count: number;
  tables: string[];
  ddl: string;
  sample_questions: SampleQuestionItem[];
}

export interface SchemasResponse {
  databases_dir: string | null;
  schemas: SchemaSummaryItem[];
}

export interface SandboxExecutionPreview {
  success: boolean;
  columns: string[];
  rows: unknown[][];
  total_rows: number;
  truncated: boolean;
  latency_ms: number;
  error_category: string;
  error_message: string | null;
}

export interface ModelGenerationComparison {
  model_key: string;
  model_label: string;
  sql: string;
  source: string;
  gen_latency_ms: number;
  gen_error: string | null;
  exact_match: boolean | null;
  error_category: string;
  error_reason: string | null;
  execution: SandboxExecutionPreview | null;
}

export interface GenerateRequest {
  db_id: string;
  question: string;
  evidence: string;
  models: string[];
  mode: "auto" | "replay" | "live";
  gold_sql: string | null;
}

export interface GenerateResponse {
  db_id: string;
  question: string;
  evidence: string;
  has_sqlite: boolean;
  gold_sql: string | null;
  gold_execution: SandboxExecutionPreview | null;
  results: ModelGenerationComparison[];
}
