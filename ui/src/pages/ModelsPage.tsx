import { EmptyState } from "../components/QueryState";
import { PageHeader } from "../components/PageHeader";
import { Panel } from "../components/Panel";

export function ModelsPage() {
  return (
    <>
      <PageHeader title="Models" description="Registered model endpoints." />
      <Panel title="All models">
        <EmptyState title="The model list arrives in UI-5." />
      </Panel>
    </>
  );
}
