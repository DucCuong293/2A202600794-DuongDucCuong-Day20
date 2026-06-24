"""Command-line entrypoint for the Multi-Agent Research Lab."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.schemas import ResearchQuery
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.evaluation.benchmark import DEFAULT_QUERIES, run_comparison
from multi_agent_research_lab.evaluation.report import render_full_report
from multi_agent_research_lab.graph.baseline import SingleAgentBaseline
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.observability.logging import configure_logging
from multi_agent_research_lab.observability.tracing import Tracer
from multi_agent_research_lab.services.storage import LocalArtifactStore

app = typer.Typer(help="Multi-Agent Research Lab CLI", no_args_is_help=True)
console = Console()


def _init() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)


def _print_state(state: ResearchState, provider: str) -> None:
    console.print(Panel.fit(state.final_answer or "(no answer)", title="Final Answer"))
    table = Table(title="Run summary")
    table.add_column("metric")
    table.add_column("value")
    table.add_row("status", state.status.value)
    table.add_row("provider", provider)
    table.add_row("route_history", " → ".join(state.route_history) or "(n/a)")
    table.add_row("iterations", str(state.iteration))
    table.add_row("sources", str(len(state.sources)))
    table.add_row("tokens", str(state.token_usage.total_tokens))
    table.add_row("cost_usd", f"{state.cost_estimate:.6f}")
    table.add_row("latency_ms", f"{state.latency_ms:.1f}")
    if state.errors:
        table.add_row("errors", "; ".join(state.errors))
    console.print(table)


@app.command()
def baseline(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
    max_sources: Annotated[int, typer.Option("--max-sources", help="Max sources")] = 5,
) -> None:
    """Run the single-agent baseline."""

    _init()
    state = ResearchState(request=ResearchQuery(query=query, max_sources=max_sources))
    engine = SingleAgentBaseline()
    tracer = Tracer(query)
    engine.run(state, tracer)
    tracer.finish(state.status.value)
    _print_state(state, engine.llm.provider)
    console.print(f"[dim]Trace: {tracer.path}[/dim]")


@app.command("multi-agent")
def multi_agent(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
    max_sources: Annotated[int, typer.Option("--max-sources", help="Max sources")] = 5,
) -> None:
    """Run the supervisor-coordinated multi-agent workflow."""

    _init()
    state = ResearchState(request=ResearchQuery(query=query, max_sources=max_sources))
    workflow = MultiAgentWorkflow()
    tracer = Tracer(query)
    workflow.run(state, tracer)
    tracer.finish(state.status.value)
    _print_state(state, workflow.researcher.llm.provider)
    console.print(f"[dim]Trace: {tracer.path}[/dim]")


@app.command()
def benchmark(
    queries_file: Annotated[
        Path | None, typer.Option("--queries-file", help="Optional newline-delimited queries file")
    ] = None,
    output: Annotated[str, typer.Option("--output", help="Report path")] = "benchmark_report.md",
) -> None:
    """Benchmark single-agent vs multi-agent and write reports/benchmark_report.md."""

    _init()
    settings = get_settings()
    queries = DEFAULT_QUERIES
    if queries_file and queries_file.exists():
        queries = [
            ln.strip() for ln in queries_file.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]

    console.print(f"[bold]Running benchmark over {len(queries)} queries...[/bold]")
    result = run_comparison(queries, settings, trace_dir=Path("reports/traces"))

    provider = SingleAgentBaseline(settings=settings).llm.provider
    report_md = render_full_report(result, provider=provider)
    store = LocalArtifactStore()
    path = store.write_text(output, report_md)

    table = Table(title="Aggregate metrics")
    for col in ["Run", "Latency(s)", "Cost($)", "Quality", "CiteCov", "Tokens", "FailRate"]:
        table.add_column(col)
    for m in result.metrics:
        table.add_row(
            m.run_name,
            f"{m.latency_seconds:.3f}",
            f"{m.estimated_cost_usd:.6f}",
            f"{m.quality_score:.1f}",
            f"{m.citation_coverage:.2f}",
            str(m.total_tokens),
            f"{m.failure_rate:.2f}",
        )
    console.print(table)
    console.print(f"[green]Report written to {path}[/green]")
    console.print("[dim]Traces under reports/traces/[/dim]")


if __name__ == "__main__":
    app()
