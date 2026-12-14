import { screen, within } from "@testing-library/react";

import { renderRoute, stubPendingFetch } from "../test/render";

beforeEach(() => {
  stubPendingFetch();
});

test("renders the shell landmarks", () => {
  renderRoute("/runs");

  expect(screen.getByRole("banner")).toBeInTheDocument();
  expect(screen.getByRole("main")).toHaveAttribute("id", "main");
  expect(screen.getByRole("link", { name: "Skip to content" })).toHaveAttribute("href", "#main");
});

test("primary navigation lists the four sections in order", () => {
  renderRoute("/runs");

  const nav = screen.getByRole("navigation", { name: "Primary" });
  const links = within(nav).getAllByRole("link");
  expect(links.map((link) => link.textContent)).toEqual(["Runs", "Compare", "Datasets", "Models"]);
  expect(links.map((link) => link.getAttribute("href"))).toEqual([
    "/runs",
    "/compare",
    "/datasets",
    "/models",
  ]);
});
