import { screen, within } from "@testing-library/react";

import { renderRoute, stubPendingFetch } from "../test/render";

beforeEach(() => {
  stubPendingFetch();
});

function primaryNav() {
  return screen.getByRole("navigation", { name: "Primary" });
}

test.each([
  { path: "/runs", heading: "Runs", navLabel: "Runs" },
  { path: "/compare", heading: "Compare", navLabel: "Compare" },
  { path: "/datasets", heading: "Datasets", navLabel: "Datasets" },
  { path: "/models", heading: "Models", navLabel: "Models" },
])("$path renders its page and marks its nav link current", ({ path, heading, navLabel }) => {
  renderRoute(path);

  expect(screen.getByRole("heading", { level: 1, name: heading })).toBeInTheDocument();
  const nav = primaryNav();
  expect(within(nav).getByRole("link", { name: navLabel })).toHaveAttribute("aria-current", "page");
  for (const other of within(nav).getAllByRole("link")) {
    if (other.textContent !== navLabel) {
      expect(other).not.toHaveAttribute("aria-current");
    }
  }
});

test("/ redirects to /runs", () => {
  const { router } = renderRoute("/");

  expect(router.state.location.pathname).toBe("/runs");
  expect(screen.getByRole("heading", { level: 1, name: "Runs" })).toBeInTheDocument();
});

test("/runs/:id shows the run id and keeps Runs current", () => {
  renderRoute("/runs/42");

  expect(screen.getByRole("heading", { level: 1, name: "Run 42" })).toBeInTheDocument();
  expect(within(primaryNav()).getByRole("link", { name: "Runs" })).toHaveAttribute("aria-current", "page");
});

test("the compare page has baseline and candidate panels", () => {
  renderRoute("/compare");

  expect(screen.getByRole("region", { name: "Baseline" })).toBeInTheDocument();
  expect(screen.getByRole("region", { name: "Candidate" })).toBeInTheDocument();
});

test("an unknown path renders the 404 page inside the shell", () => {
  renderRoute("/no/such/page");

  expect(screen.getByRole("heading", { level: 1, name: "Page not found" })).toBeInTheDocument();
  expect(screen.getByText("/no/such/page")).toBeInTheDocument();
  expect(within(primaryNav()).queryByRole("link", { current: "page" })).toBeNull();
});
