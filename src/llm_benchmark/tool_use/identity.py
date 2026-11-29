"""Version constants for tool-use run identity; dependency-free by design."""

from __future__ import annotations

# Bump when evaluation or taxonomy semantics change. Previous: "tool-exact-v1".
TOOL_EVALUATOR_VERSION = "tool-trajectory-v1"

# Bump when manifest/summary/results shapes change. Previous: 2 (before
# results rows recorded loop_latency_ms and the manifest trace_status).
TOOL_ARTIFACT_SCHEMA_VERSION = 3

# `schema_version` written on each results.jsonl row. Previous: 2 (before
# provider_outcomes/tool_outcomes carried loop_latency_ms).
TOOL_RESULT_ROW_SCHEMA_VERSION = 3

# trace.jsonl rows use the shared trace schema (llm_benchmark.trace
# TRACE_SCHEMA_VERSION), versioned independently of these constants.
