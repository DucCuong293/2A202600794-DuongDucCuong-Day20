"""Benchmark + report generation tests."""

from pathlib import Path

from multi_agent_research_lab.core.config import Settings
from multi_agent_research_lab.evaluation.benchmark import run_comparison
from multi_agent_research_lab.evaluation.report import render_full_report, render_markdown_report
from multi_agent_research_lab.services.storage import LocalArtifactStore


def test_run_comparison_produces_metrics_for_both_architectures() -> None:
    settings = Settings(OPENAI_API_KEY=None, TAVILY_API_KEY=None)
    queries = ["Explain when multi-agent systems outperform single-agent systems"]
    result = run_comparison(queries, settings, trace_dir=Path("reports/traces"))
    names = {m.run_name for m in result.metrics}
    assert names == {"single-agent", "multi-agent"}
    for m in result.metrics:
        assert m.quality_score is not None
        assert m.citation_coverage is not None
        assert m.failure_rate is not None
        assert m.total_tokens and m.total_tokens > 0
    assert result.sample_trace  # multi-agent trace captured


def test_full_report_renders_and_writes(tmp_path: Path) -> None:
    settings = Settings(OPENAI_API_KEY=None, TAVILY_API_KEY=None)
    result = run_comparison(
        ["Summarize best practices for tracing and evaluating LLM agents"],
        settings,
        trace_dir=tmp_path / "traces",
    )
    report = render_full_report(result, provider="mock")
    assert "Benchmark Report" in report
    assert "single-agent" in report and "multi-agent" in report
    store = LocalArtifactStore(root=tmp_path)
    path = store.write_text("benchmark_report.md", report)
    assert path.exists()


def test_simple_markdown_report_backwards_compatible() -> None:
    from multi_agent_research_lab.core.schemas import BenchmarkMetrics

    report = render_markdown_report([BenchmarkMetrics(run_name="baseline", latency_seconds=1.23)])
    assert "Benchmark Report" in report
    assert "baseline" in report
