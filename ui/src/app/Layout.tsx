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
    <div className="relative min-h-dvh">
      {/* Kept above the viewport until focused, then shown over the header's
          top-left corner with an opaque fill. (sr-only + focus:not-sr-only reset
          the padding to 0, so the logo showed through.) */}
      <a
        href="#main"
        className="absolute left-4 top-3 z-50 inline-block -translate-y-[300%] rounded-pill border border-text bg-raised px-4 py-2 text-sm font-medium text-text shadow-lg focus:translate-y-0"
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
