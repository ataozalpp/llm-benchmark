import type { ReactNode } from "react";

// One pattern for every server-backed view: a query is loading, failed,
// succeeded with nothing to show, or succeeded with data. Screens hand their
// TanStack Query result to <QueryState> and render only the ready case.

export function LoadingState({ label = "Loading…" }: { label?: string }) {
  return (
    <p role="status" className="flex items-center gap-2 py-6 text-sm text-muted">
      <span aria-hidden="true" className="size-2 animate-pulse rounded-full bg-muted" />
      {label}
    </p>
  );
}

type ErrorStateProps = {
  title?: string;
  error: unknown;
  onRetry?: () => void;
};

export function ErrorState({ title = "Could not load data", error, onRetry }: ErrorStateProps) {
  return (
    <div role="alert" className="rounded-panel border border-danger/40 bg-raised p-4 text-sm">
      <p className="font-medium text-danger">{title}</p>
      <p className="mt-1 font-mono text-xs text-muted">{describeError(error)}</p>
      {onRetry !== undefined && (
        <button
          type="button"
          onClick={onRetry}
          className="mt-3 rounded-pill border border-line px-3 py-1 text-text hover:bg-surface"
        >
          Try again
        </button>
      )}
    </div>
  );
}

type EmptyStateProps = {
  title: string;
  children?: ReactNode;
};

export function EmptyState({ title, children }: EmptyStateProps) {
  return (
    <div className="rounded-panel border border-dashed border-line px-4 py-8 text-center">
      <p className="text-sm font-medium">{title}</p>
      {children !== undefined && <div className="mt-1 text-sm text-muted">{children}</div>}
    </div>
  );
}

/** The fields <QueryState> reads; a TanStack `UseQueryResult` satisfies it. */
export type QueryLike<T> =
  | { status: "pending"; data: undefined; error: unknown; refetch: () => unknown }
  | { status: "error"; data: T | undefined; error: unknown; refetch: () => unknown }
  | { status: "success"; data: T; error: unknown; refetch: () => unknown };

type QueryStateProps<T> = {
  query: QueryLike<T>;
  isEmpty?: (data: T) => boolean;
  loadingLabel?: string;
  errorTitle?: string;
  emptyTitle?: string;
  emptyHint?: ReactNode;
  children: (data: T) => ReactNode;
};

export function QueryState<T>({
  query,
  isEmpty,
  loadingLabel,
  errorTitle,
  emptyTitle = "Nothing to show yet",
  emptyHint,
  children,
}: QueryStateProps<T>) {
  if (query.status === "pending") {
    return <LoadingState {...(loadingLabel !== undefined && { label: loadingLabel })} />;
  }
  if (query.status === "error") {
    return (
      <ErrorState
        error={query.error}
        onRetry={() => void query.refetch()}
        {...(errorTitle !== undefined && { title: errorTitle })}
      />
    );
  }
  if (isEmpty?.(query.data) === true) {
    return <EmptyState title={emptyTitle}>{emptyHint}</EmptyState>;
  }
  return <>{children(query.data)}</>;
}

function describeError(error: unknown): string {
  return error instanceof Error ? error.message : "Unknown error";
}
