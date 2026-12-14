import type { ReactNode } from "react";

type PageHeaderProps = {
  title: string;
  description?: ReactNode;
};

export function PageHeader({ title, description }: PageHeaderProps) {
  return (
    // A <div>, not <header>: the page's only banner landmark is the top bar.
    <div className="mb-6">
      {/* React 19 hoists <title> into <head>. */}
      <title>{`${title} · LLM Benchmark`}</title>
      <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
      {description !== undefined && <p className="mt-1 text-sm text-muted">{description}</p>}
    </div>
  );
}
