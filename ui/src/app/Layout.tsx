import { Link, NavLink, Outlet } from "react-router";

import { HealthIndicator } from "../components/HealthIndicator";

export const NAV_ITEMS = [
  { to: "/runs", label: "Runs" },
  { to: "/compare", label: "Compare" },
  { to: "/datasets", label: "Datasets" },
  { to: "/models", label: "Models" },
] as const;

function navLinkClass({ isActive }: { isActive: boolean }): string {
  const base = "block rounded-pill px-4 py-1.5 text-sm transition-colors";
  return isActive ? `${base} bg-raised text-text` : `${base} text-muted hover:text-text`;
}

export function Layout() {
  return (
    <div className="min-h-dvh">
      <a
        href="#main"
        className="sr-only rounded-pill bg-raised px-4 py-2 text-sm focus:not-sr-only focus:absolute focus:left-4 focus:top-3 focus:z-10"
      >
        Skip to content
      </a>
      <header className="border-b border-line bg-surface">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-6 gap-y-3 px-6 py-3">
          <Link to="/runs" className="font-mono text-sm font-semibold tracking-tight">
            llm-benchmark
          </Link>
          <nav aria-label="Primary">
            <ul className="flex gap-1 rounded-pill border border-line bg-bg p-1">
              {NAV_ITEMS.map((item) => (
                <li key={item.to}>
                  <NavLink to={item.to} className={navLinkClass}>
                    {item.label}
                  </NavLink>
                </li>
              ))}
            </ul>
          </nav>
          <div className="ml-auto">
            <HealthIndicator />
          </div>
        </div>
      </header>
      {/* tabIndex lets the skip link move focus here; main is not a control, so no ring. */}
      <main id="main" tabIndex={-1} className="mx-auto max-w-6xl px-6 py-8 outline-none">
        <Outlet />
      </main>
    </div>
  );
}
