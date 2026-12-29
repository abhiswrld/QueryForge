import type {
  EvalSummaryResponse,
  GenerateRequest,
  GenerateResponse,
  HealthStatus,
  SchemasResponse,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) || "/api";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text || res.statusText}`);
  }
  return (await res.json()) as T;
}

export function fetchHealth(): Promise<HealthStatus> {
  return requestJson<HealthStatus>("/health");
}

export function fetchEvalSummary(): Promise<EvalSummaryResponse> {
  return requestJson<EvalSummaryResponse>("/eval-summary");
}

export function fetchSchemas(): Promise<SchemasResponse> {
  return requestJson<SchemasResponse>("/schemas");
}

export function generateComparison(payload: GenerateRequest): Promise<GenerateResponse> {
  return requestJson<GenerateResponse>("/generate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
