"""Tracing hooks.

Provider-agnostic by design. A run produces an in-memory list of structured ``TraceEvent``
records that are also streamed to a JSONL file under ``reports/traces/`` and logged to the
console. LangSmith / Langfuse / OpenTelemetry can be layered on top via ``trace_span``.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger("trace")


class TraceEvent(BaseModel):
    run_id: str
    step: int
    agent: str
    event: str
    route_decision: str | None = None
    input_summary: str = ""
    output_summary: str = ""
    latency_ms: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    error: str | None = None
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


def _summarize(text: str | None, limit: int = 220) -> str:
    if not text:
        return ""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class Tracer:
    """Collects trace events for one run and persists them as JSONL."""

    def __init__(
        self,
        query: str,
        run_id: str | None = None,
        trace_dir: Path = Path("reports/traces"),
        *,
        echo: bool = True,
    ) -> None:
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.query = query
        self.events: list[TraceEvent] = []
        self.echo = echo
        self._step = 0
        self.trace_dir = trace_dir
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.trace_dir / f"trace_{self.run_id}.jsonl"
        # Header record so each file is self-describing.
        self._write_line({"run_id": self.run_id, "query": query, "event": "run_start"})

    def log(
        self,
        agent: str,
        event: str,
        *,
        route_decision: str | None = None,
        input_summary: str | None = None,
        output_summary: str | None = None,
        latency_ms: float = 0.0,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cost_usd: float | None = None,
        error: str | None = None,
    ) -> TraceEvent:
        self._step += 1
        record = TraceEvent(
            run_id=self.run_id,
            step=self._step,
            agent=agent,
            event=event,
            route_decision=route_decision,
            input_summary=_summarize(input_summary),
            output_summary=_summarize(output_summary),
            latency_ms=round(latency_ms, 2),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            error=error,
        )
        self.events.append(record)
        self._write_line(record.model_dump())
        if self.echo:
            msg = f"[{self.run_id}] step={record.step} {agent}:{event}"
            if route_decision:
                msg += f" -> {route_decision}"
            if error:
                logger.error("%s ERROR: %s", msg, error)
            else:
                logger.info(msg)
        return record

    def _write_line(self, payload: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def finish(self, status: str) -> None:
        self._write_line({"run_id": self.run_id, "event": "run_end", "status": status})


@contextmanager
def trace_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    """Minimal span context (kept for compatibility / provider integration points)."""

    started = perf_counter()
    span: dict[str, Any] = {"name": name, "attributes": attributes or {}, "duration_seconds": None}
    try:
        yield span
    finally:
        span["duration_seconds"] = perf_counter() - started
