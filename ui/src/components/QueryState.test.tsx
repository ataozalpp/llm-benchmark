import { render, screen } from "@testing-library/react";

import { QueryState, type QueryLike } from "./QueryState";

function renderState(query: QueryLike<string[]>) {
  render(
    <QueryState query={query} isEmpty={(items) => items.length === 0} emptyTitle="No runs">
      {(items) => <ul>{items.map((item) => <li key={item}>{item}</li>)}</ul>}
    </QueryState>,
  );
}

const refetch = () => undefined;

test("loading", () => {
  renderState({ status: "pending", data: undefined, error: null, refetch });
  expect(screen.getByRole("status")).toHaveTextContent("Loading…");
});

test("error shows the message and retries on demand", () => {
  const retry = vi.fn();
  renderState({ status: "error", data: undefined, error: new Error("HTTP 500"), refetch: retry });

  expect(screen.getByRole("alert")).toHaveTextContent("HTTP 500");
  screen.getByRole("button", { name: "Try again" }).click();
  expect(retry).toHaveBeenCalledOnce();
});

test("empty", () => {
  renderState({ status: "success", data: [], error: null, refetch });
  expect(screen.getByText("No runs")).toBeInTheDocument();
  expect(screen.queryByRole("list")).toBeNull();
});

test("ready renders the data", () => {
  renderState({ status: "success", data: ["run-1", "run-2"], error: null, refetch });
  expect(screen.getAllByRole("listitem").map((item) => item.textContent)).toEqual(["run-1", "run-2"]);
});
