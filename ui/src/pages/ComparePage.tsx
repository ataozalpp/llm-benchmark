import { EmptyState } from "../components/QueryState";
import { PageHeader } from "../components/PageHeader";
import { Panel } from "../components/Panel";

function Swatch({ className }: { className: string }) {
  return <span aria-hidden="true" className={`size-2.5 rounded-full ${className}`} />;
}

export function ComparePage() {
  return (
    <>
      <PageHeader title="Compare" description="Baseline and candidate runs side by side." />
      <div className="grid gap-4 md:grid-cols-2">
        <Panel title="Baseline" marker={<Swatch className="bg-baseline" />}>
          <EmptyState title="Run selection arrives in UI-3." />
        </Panel>
        <Panel title="Candidate" marker={<Swatch className="bg-candidate" />}>
          <EmptyState title="Run selection arrives in UI-3." />
        </Panel>
      </div>
    </>
  );
}
