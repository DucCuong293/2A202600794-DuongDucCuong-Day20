"""Benchmark report rendering."""

from __future__ import annotations

from multi_agent_research_lab.core.schemas import BenchmarkMetrics
from multi_agent_research_lab.evaluation.benchmark import BenchmarkResult


def _metrics_table(metrics: list[BenchmarkMetrics]) -> str:
    """Render just the aggregate metrics table (no heading)."""

    lines = [
        "| Run | Latency (s) | Cost (USD) | Quality | Citation Cov. | Tokens | Failure Rate "
        "| Notes |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in metrics:
        cost = "" if item.estimated_cost_usd is None else f"{item.estimated_cost_usd:.6f}"
        quality = "" if item.quality_score is None else f"{item.quality_score:.1f}"
        cov = "" if item.citation_coverage is None else f"{item.citation_coverage:.2f}"
        tokens = "" if item.total_tokens is None else str(item.total_tokens)
        fail = "" if item.failure_rate is None else f"{item.failure_rate:.2f}"
        lines.append(
            f"| {item.run_name} | {item.latency_seconds:.3f} | {cost} | {quality} | "
            f"{cov} | {tokens} | {fail} | {item.notes} |"
        )
    return "\n".join(lines)


def render_markdown_report(metrics: list[BenchmarkMetrics]) -> str:
    """Render a standalone metrics comparison report (kept compatible with the skeleton)."""

    return "# Benchmark Report\n\n" + _metrics_table(metrics) + "\n"


def _per_query_table(result: BenchmarkResult) -> str:
    lines = [
        "| Architecture | Query | Latency (s) | Quality | Citation Cov. | Tokens | Status |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in result.records:
        q = r.query if len(r.query) <= 48 else r.query[:45] + "…"
        lines.append(
            f"| {r.architecture} | {q} | {r.latency_seconds:.3f} | {r.quality:.1f} | "
            f"{r.citation_coverage:.2f} | {r.total_tokens} | {r.status} |"
        )
    return "\n".join(lines)


def _sample_trace_block(result: BenchmarkResult, max_rows: int = 12) -> str:
    if not result.sample_trace:
        return "_No trace captured._"
    lines = [
        "| Step | Agent | Event | Route | Latency (ms) | Output summary |",
        "|---:|---|---|---|---:|---|",
    ]
    for e in result.sample_trace[:max_rows]:
        if "step" not in e:
            continue
        lines.append(
            f"| {e.get('step')} | {e.get('agent')} | {e.get('event')} | "
            f"{e.get('route_decision') or ''} | {e.get('latency_ms', 0)} | "
            f"{(e.get('output_summary') or '')[:60]} |"
        )
    return "\n".join(lines)


def render_full_report(result: BenchmarkResult, *, provider: str = "mock") -> str:
    """Render the complete benchmark_report.md content."""

    by_name = {m.run_name: m for m in result.metrics}
    single = by_name.get("single-agent")
    multi = by_name.get("multi-agent")

    def _delta() -> str:
        if not (single and multi and single.quality_score and multi.quality_score):
            return ""
        dq = multi.quality_score - single.quality_score
        dl = multi.latency_seconds - single.latency_seconds
        dc = (multi.estimated_cost_usd or 0) - (single.estimated_cost_usd or 0)
        return (
            f"- **Quality**: multi-agent {multi.quality_score:.1f} vs single "
            f"{single.quality_score:.1f} (Δ {dq:+.1f})\n"
            f"- **Latency**: multi-agent {multi.latency_seconds:.3f}s vs single "
            f"{single.latency_seconds:.3f}s (Δ {dl:+.3f}s)\n"
            f"- **Cost**: multi-agent ${multi.estimated_cost_usd:.6f} vs single "
            f"${single.estimated_cost_usd:.6f} (Δ ${dc:+.6f})\n"
        )

    sections = [
        "# Multi-Agent Research System — Benchmark Report",
        "",
        f"_LLM provider for this run: **{provider}**. "
        "With `mock` the numbers are deterministic; set `OPENAI_API_KEY` for real-model runs._",
        "",
        "## 1. Lab objective",
        "Build a multi-agent research system that takes a long research question, retrieves "
        "and references information, analyses it, and writes a final cited answer — then "
        "compare a **single-agent baseline** against a **supervisor-coordinated multi-agent "
        "workflow** (Researcher → Analyst → Writer) on concrete metrics.",
        "",
        "## 2. Single-agent architecture",
        "One generalist agent does research + analysis + writing in a single LLM pass over the "
        "retrieved sources. Simple and cheap, but no separation of concerns and no internal "
        "validation loop.",
        "",
        "```text",
        "Query -> [search] -> Single Agent (research+analyse+write) -> Answer",
        "```",
        "",
        "## 3. Multi-agent architecture",
        "A deterministic Supervisor routes the shared state through specialised workers and "
        "enforces guardrails (max iterations, timeout, retry, validation, fallback).",
        "",
        "```text",
        "Query",
        "  -> Supervisor (router)",
        "       |-- Researcher -> sources + research_notes",
        "       |-- Analyst    -> analysis_notes (findings, comparison, risks, outline)",
        "       |-- Writer     -> final_answer (+ citations, self-check)",
        "       |-- (Critic)   -> citation-coverage review",
        "  -> validate -> done | retry writer | fallback",
        "```",
        "",
        "## 4. Metric comparison (aggregate)",
        "",
        _metrics_table(result.metrics),
        "",
        "### Head-to-head",
        _delta() or "_Insufficient data for delta._",
        "",
        "### Per-query detail",
        "",
        _per_query_table(result),
        "",
        "## 5. Example trace (multi-agent, first query)",
        "",
        _sample_trace_block(result),
        "",
        "## 6. When multi-agent is better",
        "- Long, multi-part research questions where a dedicated Researcher improves recall and "
        "a separate Writer improves structure.",
        "- Tasks that benefit from an explicit validation/critic loop and citation grounding.",
        "- Workloads where traceability and per-role debugging matter.",
        "",
        "## 7. When NOT to use multi-agent",
        "- Short factual lookups: the extra Supervisor/Analyst hops add latency and token cost "
        "for little quality gain.",
        "- Tight latency or cost budgets.",
        "- Tasks that are not decomposable into distinct roles.",
        "",
        "## 8. Failure modes & fixes",
        "| Failure mode | Symptom | Guardrail / fix |",
        "|---|---|---|",
        "| Infinite loop | agent never completes | `max_iterations` + `timeout_seconds` "
        "stop condition |",
        "| Weak/short answer | fails validation | supervisor retries Writer up to "
        "`agent_max_retries`, then accepts with limitations |",
        "| LLM/provider failure | exception or empty output | retry, then deterministic "
        "mock fallback |",
        "| Search returns nothing | no sources | local knowledge-base fallback always "
        "returns top-k |",
        "| Hallucinated citation | `[n]` with no source | Critic flags invalid indices; "
        "Writer only cites retrieved sources |",
        "| Lost context on hand-off | agents disagree | single shared `ResearchState` is "
        "the source of truth |",
        "",
        "## 9. How to improve further",
        "- Add an LLM-as-judge for quality scoring alongside the deterministic rubric.",
        "- Parallelise Researcher sub-queries.",
        "- Add semantic retrieval (embeddings) to the local KB.",
        "- Stream traces to LangSmith/Langfuse for richer dashboards.",
        "",
    ]
    return "\n".join(sections) + "\n"
