import { useId, type ReactNode } from "react";

type PanelProps = {
  title: string;
  /** Optional element before the title, e.g. a baseline/candidate swatch. */
  marker?: ReactNode;
  children: ReactNode;
};

export function Panel({ title, marker, children }: PanelProps) {
  const headingId = useId();
  return (
    <section aria-labelledby={headingId} className="rounded-panel border border-line bg-surface p-5">
      <h2 id={headingId} className="mb-4 flex items-center gap-2 text-sm font-medium text-muted">
        {marker}
        {title}
      </h2>
      {children}
    </section>
  );
}
