import { useQuery } from "@tanstack/react-query";

import { fetchHealth } from "../api/health";

export const HEALTH_REFETCH_MS = 15_000;

const STATES = {
  pending: { label: "Checking API…", dot: "bg-muted animate-pulse" },
  success: { label: "API reachable", dot: "bg-candidate" },
  error: { label: "API unreachable", dot: "bg-danger" },
} as const;

/** Small header badge for GET /health. The text carries the state; the dot only repeats it. */
export function HealthIndicator() {
  const query = useQuery({
    queryKey: ["health"],
    queryFn: fetchHealth,
    refetchInterval: HEALTH_REFETCH_MS,
    // Report an outage at once instead of after the default retry backoff.
    retry: false,
  });
  const state = STATES[query.status];

  return (
    <p
      role="status"
      aria-live="polite"
      data-state={query.status}
      className="flex items-center gap-2 rounded-pill border border-line bg-bg px-3 py-1 text-xs text-muted"
    >
      <span aria-hidden="true" className={`size-2 rounded-full ${state.dot}`} />
      {state.label}
    </p>
  );
}
