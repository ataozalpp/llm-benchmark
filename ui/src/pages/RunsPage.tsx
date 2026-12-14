import { EmptyState } from "../components/QueryState";
import { PageHeader } from "../components/PageHeader";
import { Panel } from "../components/Panel";

export function RunsPage() {
  return (
    <>
      <PageHeader title="Runs" description="Recorded benchmark, RAG and tool-use runs." />
      <Panel title="All runs">
        <EmptyState title="The run list arrives in UI-2." />
      </Panel>
    </>
  );
}
