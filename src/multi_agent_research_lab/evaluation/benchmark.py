"""Benchmark engine: single-agent vs multi-agent.

Metrics computed per query and aggregated per architecture:
  * latency (wall-clock seconds)
  * cost (estimated USD from token usage) and total tokens
  * quality (deterministic 0-10 rubric, reproducible without an LLM judge)
  * citation coverage (key claims with a source / total key claims)
  * failure rate (runs that fell back or errored / total runs)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

from multi_agent_research_lab.agents.critic import citation_coverage
from multi_agent_research_lab.core.config import Settings, get_settings
from multi_agent_research_lab.core.schemas import BenchmarkMetrics, ResearchQuery, RunStatus
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.graph.baseline import SingleAgentBaseline
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.observability.tracing import Tracer

Runner = Callable[[str], ResearchState]

DEFAULT_QUERIES = [
    "Research GraphRAG state-of-the-art and write a 500-word summary",
    "Compare LangGraph and traditional agent orchestration for production AI apps",
    "Explain when multi-agent systems outperform single-agent systems",
    "Analyze the risks of using autonomous agents in research workflows",
    "Summarize best practices for tracing and evaluating LLM agents",
]


def quality_score(state: ResearchState, min_words: int) -> float:
    """Deterministic 0-10 rubric over the produced state."""

    answer = state.final_answer or ""
    words = len(answer.split())
    score = 0.0
    # answers the query / sufficient length (0-2)
    score += 2.0 if words >= min_words else (1.0 if words >= min_words // 2 else 0.0)
    # clear structure (0-2)
    score += 2.0 if ("#" in answer or "\n-" in answer) else 0.0
    # uses sources at all (0-2)
    score += 2.0 if "[" in answer and state.citations else 0.0
    # citation coverage of key claims (0-2)
    score += 2.0 * citation_coverage(answer, len(state.sources))
    # mentions limitations (0-1)
    score += 1.0 if "limitation" in answer.lower() else 0.0
    # genuine synthesis, not just snippets (0-1)
    score += 1.0 if (state.analysis_notes or "synthesis" in answer.lower()) else 0.0
    return round(min(score, 10.0), 2)


@dataclass
class QueryRecord:
    architecture: str
    query: str
    latency_seconds: float
    quality: float
    citation_coverage: float
    total_tokens: int
    cost_usd: float
    status: str
    failed: bool
    run_id: str


@dataclass
class BenchmarkResult:
    metrics: list[BenchmarkMetrics] = field(default_factory=list)
    records: list[QueryRecord] = field(default_factory=list)
    sample_trace: list[dict[str, Any]] = field(default_factory=list)


def _runner_state(query: str, settings: Settings, max_sources: int) -> ResearchState:
    return ResearchState(
        request=ResearchQuery(query=query, max_sources=max_sources),
        max_iterations=settings.max_iterations,
    )


def run_benchmark(
    run_name: str, query: str, runner: Runner
) -> tuple[ResearchState, BenchmarkMetrics]:
    """Backwards-compatible single-run helper (kept from the skeleton, now enriched)."""

    settings = get_settings()
    started = perf_counter()
    state = runner(query)
    latency = perf_counter() - started
    failed = state.status in (RunStatus.FAILED, RunStatus.FALLBACK)
    metrics = BenchmarkMetrics(
        run_name=run_name,
        latency_seconds=round(latency, 4),
        estimated_cost_usd=round(state.cost_estimate, 6),
        quality_score=quality_score(state, settings.min_answer_words),
        citation_coverage=citation_coverage(state.final_answer or "", len(state.sources)),
        total_tokens=state.token_usage.total_tokens,
        failure_rate=1.0 if failed else 0.0,
        num_failures=1 if failed else 0,
        status=state.status.value,
    )
    return state, metrics


def _aggregate(architecture: str, records: list[QueryRecord]) -> BenchmarkMetrics:
    n = len(records)
    failures = sum(1 for r in records if r.failed)

    def avg(key: str) -> float:
        return round(sum(getattr(r, key) for r in records) / n, 4) if n else 0.0

    return BenchmarkMetrics(
        run_name=architecture,
        latency_seconds=avg("latency_seconds"),
        estimated_cost_usd=round(sum(r.cost_usd for r in records), 6),
        quality_score=avg("quality"),
        citation_coverage=avg("citation_coverage"),
        total_tokens=sum(r.total_tokens for r in records),
        failure_rate=round(failures / n, 3) if n else 0.0,
        num_queries=n,
        num_failures=failures,
        notes=f"avg over {n} queries",
    )


def run_comparison(
    queries: list[str] | None = None,
    settings: Settings | None = None,
    *,
    trace_dir: Path | None = None,
    max_sources: int = 5,
) -> BenchmarkResult:
    """Run baseline and multi-agent over a query set and aggregate metrics."""

    settings = settings or get_settings()
    queries = queries or DEFAULT_QUERIES
    baseline = SingleAgentBaseline(settings=settings)
    workflow = MultiAgentWorkflow(settings=settings)

    architectures: dict[str, object] = {
        "single-agent": baseline,
        "multi-agent": workflow,
    }

    result = BenchmarkResult()
    for arch_name, engine in architectures.items():
        records: list[QueryRecord] = []
        for query in queries:
            state = _runner_state(query, settings, max_sources)
            tracer = (
                Tracer(query, trace_dir=trace_dir, echo=False)
                if trace_dir is not None
                else Tracer(query, echo=False)
            )
            started = perf_counter()
            engine.run(state, tracer)  # type: ignore[attr-defined]
            latency = perf_counter() - started
            tracer.finish(state.status.value)
            failed = state.status in (RunStatus.FAILED, RunStatus.FALLBACK)
            record = QueryRecord(
                architecture=arch_name,
                query=query,
                latency_seconds=round(latency, 4),
                quality=quality_score(state, settings.min_answer_words),
                citation_coverage=citation_coverage(state.final_answer or "", len(state.sources)),
                total_tokens=state.token_usage.total_tokens,
                cost_usd=round(state.cost_estimate, 6),
                status=state.status.value,
                failed=failed,
                run_id=tracer.run_id,
            )
            records.append(record)
            if arch_name == "multi-agent" and not result.sample_trace:
                result.sample_trace = [e.model_dump() for e in tracer.events]
        result.records.extend(records)
        result.metrics.append(_aggregate(arch_name, records))
    return result
