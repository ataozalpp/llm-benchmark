import { ApiError, apiClient } from "./client";
import type { components } from "./schema";

export type HealthResponse = components["schemas"]["HealthResponse"];

export async function fetchHealth(): Promise<HealthResponse> {
  const { data, response } = await apiClient.GET("/health");
  if (data === undefined) {
    throw new ApiError("/health", response.status);
  }
  return data;
}
