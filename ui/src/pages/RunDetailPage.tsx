import { useParams } from "react-router";

import { EmptyState } from "../components/QueryState";
import { PageHeader } from "../components/PageHeader";
import { Panel } from "../components/Panel";

export function RunDetailPage() {
  const { runId = "" } = useParams();
  return (
    <>
      <PageHeader title={`Run ${runId}`} description="Identity, metrics and case results." />
      <Panel title="Overview">
        <EmptyState title="Run details arrive in UI-2." />
      </Panel>
    </>
  );
}
