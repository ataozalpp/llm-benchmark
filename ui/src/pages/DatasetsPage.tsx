import { EmptyState } from "../components/QueryState";
import { PageHeader } from "../components/PageHeader";
import { Panel } from "../components/Panel";

export function DatasetsPage() {
  return (
    <>
      <PageHeader title="Datasets" description="Registered datasets and their versions." />
      <Panel title="All datasets">
        <EmptyState title="The dataset list arrives in UI-5." />
      </Panel>
    </>
  );
}
