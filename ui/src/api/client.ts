import createClient from "openapi-fetch";

import type { paths } from "./schema";

// Every request and response type comes from schema.ts, which openapi-typescript
// generates from openapi.json (scripts/export_openapi.py). Nothing here is hand-typed.

/**
 * The API origin. Unset or empty means the UI's own origin, so in development
 * requests go through the Vite proxy; set VITE_API_BASE to call an API directly
 * (its LLM_BENCHMARK_CORS_ORIGINS must then allow the UI's origin).
 */
export function resolveApiBase(configured: string | undefined = import.meta.env.VITE_API_BASE): string {
  return configured !== undefined && configured !== "" ? configured : window.location.origin;
}

export const apiClient = createClient<paths>({
  baseUrl: resolveApiBase(),
  // Look fetch up per call instead of capturing it once, so tests can stub it.
  fetch: (request) => globalThis.fetch(request),
});

/** A non-2xx API response. Network failures reach callers as the fetch TypeError. */
export class ApiError extends Error {
  readonly status: number;
  readonly path: string;

  constructor(path: string, status: number) {
    super(`${path} responded with HTTP ${String(status)}`);
    this.name = "ApiError";
    this.path = path;
    this.status = status;
  }
}
