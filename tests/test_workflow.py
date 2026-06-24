"""End-to-end workflow, baseline, and guardrail tests."""

from pathlib import Path

from multi_agent_research_lab.core.config import Settings
from multi_agent_research_lab.core.schemas import ResearchQuery, RunStatus
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.graph.baseline import SingleAgentBaseline
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.observability.tracing import Tracer


def _settings() -> Settings:
    return Settings(OPENAI_API_KEY=None, TAVILY_API_KEY=None)


def test_multi_agent_reaches_final_answer() -> None:
    settings = _settings()
    state = ResearchState(
        request=ResearchQuery(query="Compare LangGraph and traditional agent orchestration"),
        max_iterations=settings.max_iterations,
    )
    MultiAgentWorkflow(settings).run(state)
    assert state.has_answer
    assert state.status in (RunStatus.SUCCESS, RunStatus.FALLBACK)
    assert state.route_history[:3] == ["researcher", "analyst", "writer"]
    assert state.latency_ms >= 0


def test_baseline_produces_answer() -> None:
    settings = _settings()
    state = ResearchState(
        request=ResearchQuery(query="Summarize best practices for tracing LLM agents")
    )
    SingleAgentBaseline(settings=settings).run(state)
    assert state.has_answer
    assert state.token_usage.total_tokens > 0


def test_max_iterations_is_enforced() -> None:
    settings = Settings(OPENAI_API_KEY=None, TAVILY_API_KEY=None, MAX_ITERATIONS=2)
    state = ResearchState(
        request=ResearchQuery(query="Explain multi-agent guardrails"),
        max_iterations=2,
    )
    MultiAgentWorkflow(settings).run(state)
    # supervisor records one route per iteration; never exceeds the budget by more than the
    # final terminal decision.
    assert state.iteration <= settings.max_iterations + 1


def test_trace_file_is_written(tmp_path: Path) -> None:
    settings = _settings()
    state = ResearchState(request=ResearchQuery(query="Analyze the risks of autonomous agents"))
    tracer = Tracer("risk query", trace_dir=tmp_path, echo=False)
    MultiAgentWorkflow(settings).run(state, tracer)
    tracer.finish(state.status.value)
    assert tracer.path.exists()
    assert tracer.path.read_text(encoding="utf-8").strip()
    assert len(tracer.events) > 0


def test_agent_failure_falls_back_without_infinite_loop(tmp_path: Path, monkeypatch) -> None:
    """A worker that always raises must be bounded by retries and end in a fallback answer."""

    from multi_agent_research_lab.agents.researcher import ResearcherAgent

    def boom(self, state, tracer=None):  # noqa: ANN001, ANN202
        raise RuntimeError("search backend down")

    monkeypatch.setattr(ResearcherAgent, "run", boom)
    settings = Settings(
        OPENAI_API_KEY=None, TAVILY_API_KEY=None, AGENT_MAX_RETRIES=1, MAX_ITERATIONS=6
    )
    state = ResearchState(
        request=ResearchQuery(query="Explain when multi-agent systems outperform single-agent"),
        max_iterations=6,
    )
    tracer = Tracer("forced-fail", trace_dir=tmp_path, echo=False)
    MultiAgentWorkflow(settings).run(state, tracer)
    assert state.status == RunStatus.FALLBACK
    assert state.has_answer
    assert "Limitations" in state.final_answer
    assert state.errors  # the failures were recorded
