import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";

import { stubFetch, stubPendingFetch } from "../test/render";
import { HealthIndicator } from "./HealthIndicator";

function renderIndicator() {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={queryClient}>
      <HealthIndicator />
    </QueryClientProvider>,
  );
}

function indicator() {
  return screen.getByRole("status");
}

test("shows the checking state while /health is pending", () => {
  stubPendingFetch();
  renderIndicator();

  expect(indicator()).toHaveTextContent("Checking API…");
  expect(indicator()).toHaveAttribute("data-state", "pending");
  expect(indicator()).toHaveAttribute("aria-live", "polite");
});

test("shows the API as reachable when /health returns ok", async () => {
  const fetchMock = stubFetch(() => Promise.resolve(Response.json({ status: "ok" })));
  renderIndicator();

  expect(await screen.findByText("API reachable")).toBeInTheDocument();
  expect(indicator()).toHaveAttribute("data-state", "success");
  // Status colour, not the candidate data colour.
  expect(indicator().querySelector("[aria-hidden]")).toHaveClass("bg-ok");
  const request = fetchMock.mock.calls[0]?.[0];
  expect(request?.method).toBe("GET");
  expect(new URL(request?.url ?? "").pathname).toBe("/health");
});

test("shows the API as unreachable when the request fails", async () => {
  stubFetch(() => Promise.reject(new TypeError("Failed to fetch")));
  renderIndicator();

  expect(await screen.findByText("API unreachable")).toBeInTheDocument();
  expect(indicator()).toHaveAttribute("data-state", "error");
  expect(indicator().querySelector("[aria-hidden]")).toHaveClass("bg-danger");
});

test("shows the API as unreachable when /health returns an error status", async () => {
  stubFetch(() => Promise.resolve(new Response("upstream down", { status: 503 })));
  renderIndicator();

  expect(await screen.findByText("API unreachable")).toBeInTheDocument();
});
