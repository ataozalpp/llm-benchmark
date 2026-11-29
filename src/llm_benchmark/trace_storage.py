"""Append sanitized execution events to a JSON trace artifact."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path

from .trace import (
    TraceEvent,
    TraceEventBuilder,
    TraceEventType,
    TraceFamily,
    TracePayload,
    serialize_trace_event,
    utc_now,
)


class JsonlTraceWriter:
    """Write events to a new trace file using a single writer."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._failed = False

        # The run service owns directory creation.
        # Never overwrite a trace from an existing run.
        with self.path.open("x", encoding="utf-8", newline="\n"):
            pass

    def append(self, event: TraceEvent) -> None:
        if self._failed:
            raise RuntimeError("Trace writer is unavailable after an I/O failure.")

        # Serialize before opening the file so invalid events do not
        # leave partially serialized JSON behind.
        serialized = json.dumps(
            serialize_trace_event(event),
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )

        try:
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(serialized + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError:
            # A failed append may leave an incomplete final line.
            # Do not append further events to that potentially damaged line.
            self._failed = True
            raise


class JsonlTraceRecorder:
    """Record events and append each one to ``trace.jsonl`` immediately.

    Trace persistence is best-effort: an ``OSError`` while creating or
    appending to the file disables further writes and sets ``complete`` to
    false, but never fails the run. Invalid payloads are programming errors
    and still raise.
    """

    def __init__(
        self,
        path: Path,
        *,
        family: TraceFamily,
        clock: Callable[[], str] = utc_now,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._builder = TraceEventBuilder(
            family=family, clock=clock, monotonic=monotonic
        )
        self.family = family
        self._events: list[TraceEvent] = []
        self._writer: JsonlTraceWriter | None
        try:
            self._writer = JsonlTraceWriter(path)
        except OSError:
            self._writer = None

    @property
    def complete(self) -> bool:
        """Whether every recorded event was persisted."""
        return self._writer is not None

    def record(
        self,
        event_type: TraceEventType,
        *,
        run_id: str,
        data: TracePayload,
        sample_id: str | None = None,
        model: str | None = None,
    ) -> TraceEvent:
        event = self._builder.build(
            event_type,
            run_id=run_id,
            data=data,
            sample_id=sample_id,
            model=model,
        )
        self._events.append(event)
        if self._writer is not None:
            try:
                self._writer.append(event)
            except OSError:
                self._writer = None
        return event

    def events(self) -> tuple[TraceEvent, ...]:
        return tuple(self._events)
