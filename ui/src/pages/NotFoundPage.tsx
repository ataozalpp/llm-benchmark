import { Link, useLocation } from "react-router";

import { PageHeader } from "../components/PageHeader";

export function NotFoundPage() {
  const { pathname } = useLocation();
  return (
    <>
      <PageHeader title="Page not found" />
      <p className="text-sm text-muted">
        Nothing lives at <code className="font-mono text-text">{pathname}</code>.{" "}
        <Link to="/runs" className="text-candidate underline underline-offset-4">
          Go to runs
        </Link>
      </p>
    </>
  );
}
