import type {
  EvalSummaryResponse,
  GenerateRequest,
  GenerateResponse,
  HealthStatus,
  SchemasResponse,
} from "./types";

const EXPLICIT_API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.trim() || "";
const API_BASE = EXPLICIT_API_BASE || "/api";

let staticMode = false;
const replayCache = new Map<string, Record<string, GenerateResponse>>();

function normalizeQuestion(question: string): string {
  return question.trim().toLowerCase().split(/\s+/).filter(Boolean).join(" ");
}

async function fetchJsonStrict<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text || res.statusText}`);
  }
  const contentType = res.headers.get("content-type") || "";
  if (!contentType.includes("application/json")) {
    throw new Error(`Unexpected non-JSON response from ${url}`);
  }
  return (await res.json()) as T;
}

async function requestWithStaticFallback<T>(apiPath: string, staticUrl: string): Promise<T> {
  if (EXPLICIT_API_BASE) {
    return fetchJsonStrict<T>(`${API_BASE}${apiPath}`);
  }
  if (!staticMode) {
    try {
      return await fetchJsonStrict<T>(`${API_BASE}${apiPath}`);
    } catch {
      staticMode = true;
    }
  }
  return fetchJsonStrict<T>(staticUrl);
}

export async function fetchHealth(): Promise<HealthStatus> {
  if (EXPLICIT_API_BASE) {
    return fetchJsonStrict<HealthStatus>(`${API_BASE}/health`);
  }
  if (!staticMode) {
    try {
      return await fetchJsonStrict<HealthStatus>(`${API_BASE}/health`);
    } catch {
      staticMode = true;
    }
  }
  const schemas = await fetchJsonStrict<SchemasResponse>("/demo/schemas.json");
  const sqliteCount = schemas.schemas.filter((s) => s.has_sqlite).length;
  return {
    status: "static_demo",
    inference_mode: "replay",
    databases_available: schemas.schemas.length,
    sqlite_databases: sqliteCount,
    loaded_models: [],
  };
}

export function fetchEvalSummary(): Promise<EvalSummaryResponse> {
  return requestWithStaticFallback<EvalSummaryResponse>(
    "/eval-summary",
    "/demo/eval-summary.json"
  );
}

export function fetchSchemas(): Promise<SchemasResponse> {
  return requestWithStaticFallback<SchemasResponse>("/schemas", "/demo/schemas.json");
}

async function loadDbReplay(dbId: string): Promise<Record<string, GenerateResponse>> {
  const cached = replayCache.get(dbId);
  if (cached) return cached;
  const data = await fetchJsonStrict<Record<string, GenerateResponse>>(
    `/demo/replay/${encodeURIComponent(dbId)}.json`
  );
  replayCache.set(dbId, data);
  return data;
}

export async function generateComparison(payload: GenerateRequest): Promise<GenerateResponse> {
  if (EXPLICIT_API_BASE) {
    return fetchJsonStrict<GenerateResponse>(`${API_BASE}/generate`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }
  if (!staticMode) {
    try {
      return await fetchJsonStrict<GenerateResponse>(`${API_BASE}/generate`, {
        method: "POST",
        body: JSON.stringify(payload),
      });
    } catch {
      staticMode = true;
    }
  }

  const dbReplay = await loadDbReplay(payload.db_id);
  const match = dbReplay[normalizeQuestion(payload.question)];
  if (!match) {
    throw new Error(
      "Live custom queries require a FastAPI backend (VITE_API_BASE). Select any locked BIRD-SQL test query from the preset dropdown to view pre-executed results."
    );
  }

  const byKey = new Map(match.results.map((item) => [item.model_key, item]));
  const orderedResults = payload.models
    .map((key) => byKey.get(key))
    .filter((item): item is NonNullable<typeof item> => item !== undefined);

  return {
    ...match,
    results: orderedResults,
  };
}
