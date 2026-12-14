// Type-level tests: tsc (npm run typecheck) and vitest's typecheck mode both check them.
import type { UseQueryResult } from "@tanstack/react-query";
import type { Client } from "openapi-fetch";

import type { QueryLike } from "../components/QueryState";
import { apiClient } from "./client";
import type { HealthResponse } from "./health";
import type { components, paths } from "./schema";

test("the client is typed by the generated paths", () => {
  expectTypeOf(apiClient).toEqualTypeOf<Client<paths>>();
});

test("/health data is the generated HealthResponse schema", () => {
  expectTypeOf(apiClient.GET("/health"))
    .resolves.toHaveProperty("data")
    .toEqualTypeOf<components["schemas"]["HealthResponse"] | undefined>();
  expectTypeOf<HealthResponse>().toEqualTypeOf<{ status: "ok" }>();
});

test("the generated paths include the endpoints the UI reads", () => {
  expectTypeOf<paths>().toHaveProperty("/api/v1/runs");
  expectTypeOf<paths>().toHaveProperty("/api/v1/runs/{run_id}");
  expectTypeOf<paths>().toHaveProperty("/api/v1/runs/compare");
  expectTypeOf<paths["/api/v1/runs/{run_id}"]["get"]["parameters"]["path"]>().toEqualTypeOf<{
    run_id: number;
  }>();
});

test("paths outside the schema do not type-check", () => {
  // @ts-expect-error -- not an API path
  void apiClient.GET("/api/v1/not-a-route");
});

test("a TanStack query result fits the QueryState pattern", () => {
  expectTypeOf<UseQueryResult<HealthResponse>>().toExtend<QueryLike<HealthResponse>>();
});
