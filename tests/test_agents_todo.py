"""Agent + supervisor behaviour tests (the original TODO stubs are now implemented)."""

from multi_agent_research_lab.agents import (
    AnalystAgent,
    ResearcherAgent,
    SupervisorAgent,
    WriterAgent,
)
from multi_agent_research_lab.core.config import Settings
from multi_agent_research_lab.core.schemas import ResearchQuery, Route
from multi_agent_research_lab.core.state import ResearchState


# Force the deterministic mock provider so these tests never depend on a real key in `.env`
# and never spend tokens.
def _mock_settings() -> Settings:
    return Settings(OPENAI_API_KEY=None, TAVILY_API_KEY=None)


def _state(query: str = "Explain when multi-agent systems outperform single-agent systems"):
    return ResearchState(request=ResearchQuery(query=query), max_iterations=6)


def test_researcher_populates_sources_and_notes() -> None:
    state = _state()
    ResearcherAgent(settings=_mock_settings()).run(state)
    assert state.sources, "researcher should retrieve sources"
    assert state.has_research
    assert state.citations
    assert state.token_usage.total_tokens > 0


def test_analyst_requires_research_then_produces_analysis() -> None:
    settings = _mock_settings()
    state = _state()
    ResearcherAgent(settings=settings).run(state)
    AnalystAgent(settings=settings).run(state)
    assert state.has_analysis
    assert "Key findings" in (state.analysis_notes or "")


def test_writer_produces_grounded_answer() -> None:
    settings = _mock_settings()
    state = _state()
    ResearcherAgent(settings=settings).run(state)
    AnalystAgent(settings=settings).run(state)
    WriterAgent(settings=settings).run(state)
    assert state.has_answer
    assert "[1]" in state.final_answer  # grounded in a real retrieved source
    assert "Limitations" in state.final_answer


def test_supervisor_routes_in_order() -> None:
    sup = SupervisorAgent(_mock_settings())
    state = _state()
    assert sup.decide(state).next == Route.RESEARCHER
    state.research_notes = "notes"
    assert sup.decide(state).next == Route.ANALYST
    state.analysis_notes = "analysis"
    assert sup.decide(state).next == Route.WRITER


def test_supervisor_stops_on_max_iterations() -> None:
    sup = SupervisorAgent()
    state = _state()
    state.iteration = state.max_iterations
    decision = sup.decide(state)
    assert decision.next in (Route.DONE, Route.FALLBACK)
