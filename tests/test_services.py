"""Tests for the LLM and search service clients."""

from multi_agent_research_lab.core.config import Settings
from multi_agent_research_lab.core.schemas import SourceDocument
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.services.search_client import SearchClient


def test_llm_falls_back_to_mock_without_api_key() -> None:
    settings = Settings(OPENAI_API_KEY=None)
    client = LLMClient(settings)
    assert client.provider == "mock"
    resp = client.complete(
        "system", "MODE: writer\nQUERY: test the system\n\n[SOURCES]\n[1] Doc — fact"
    )
    assert resp.content
    assert resp.input_tokens and resp.output_tokens
    assert resp.cost_usd is not None


def test_llm_mock_is_deterministic() -> None:
    client = LLMClient(Settings(OPENAI_API_KEY=None))
    prompt = "MODE: analyst\nQUERY: compare things\n\n[RESEARCH_NOTES]\n- a fact [1]"
    assert client.complete("s", prompt).content == client.complete("s", prompt).content


def test_search_returns_valid_documents() -> None:
    client = SearchClient(Settings(TAVILY_API_KEY=None))
    results = client.search("LangGraph orchestration for production", max_results=3)
    assert results and len(results) <= 3
    for doc in results:
        assert isinstance(doc, SourceDocument)
        assert doc.title and doc.snippet
        assert 0.0 <= doc.score <= 1.0


def test_search_always_returns_something() -> None:
    client = SearchClient(Settings(TAVILY_API_KEY=None))
    results = client.search("completely unrelated zzzz query", max_results=5)
    assert results  # local KB fallback never starves the researcher
