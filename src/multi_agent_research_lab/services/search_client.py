"""Search client abstraction for ResearcherAgent.

Two backends are supported:

* **Tavily** web search when ``TAVILY_API_KEY`` is configured and ``tavily-python`` is
  importable.
* A **local knowledge base** (default) that performs simple keyword scoring over a small
  curated corpus about AI agents, LangGraph, GraphRAG, evaluation, and tracing. This keeps
  the lab fully runnable with no external keys and makes results deterministic for tests.
"""

from __future__ import annotations

import logging
import re

from multi_agent_research_lab.core.config import Settings, get_settings
from multi_agent_research_lab.core.schemas import SourceDocument

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- corpus
# Each document is small but information-bearing. ``keywords`` boosts matching.
KNOWLEDGE_BASE: list[dict[str, object]] = [
    {
        "title": "GraphRAG: Graph-based Retrieval-Augmented Generation",
        "url": "https://example.org/kb/graphrag",
        "snippet": (
            "GraphRAG augments retrieval-augmented generation by building a knowledge graph "
            "of entities and relationships, then using community summaries for multi-hop, "
            "global questions. State-of-the-art systems combine graph indexing with "
            "hierarchical community summarization to outperform naive vector RAG on "
            "sense-making and 'whole-corpus' queries."
        ),
        "keywords": [
            "graphrag",
            "rag",
            "retrieval",
            "graph",
            "knowledge",
            "summary",
            "state-of-the-art",
        ],
    },
    {
        "title": "LangGraph: Stateful Orchestration for LLM Agents",
        "url": "https://example.org/kb/langgraph",
        "snippet": (
            "LangGraph models agent workflows as a directed graph of nodes with explicit, "
            "persisted state and conditional edges. Compared with ad-hoc agent loops it gives "
            "deterministic routing, checkpointing, retries, and human-in-the-loop pauses, "
            "which makes multi-agent systems easier to debug and run in production."
        ),
        "keywords": [
            "langgraph",
            "orchestration",
            "graph",
            "state",
            "agent",
            "production",
            "routing",
        ],
    },
    {
        "title": "Single-Agent vs Multi-Agent System Design",
        "url": "https://example.org/kb/multi-agent",
        "snippet": (
            "Multi-agent systems split a task across specialised roles (researcher, analyst, "
            "writer) coordinated by a supervisor. They outperform single agents when tasks are "
            "decomposable, need parallel exploration, or benefit from separation of concerns, "
            "but add latency, cost, and coordination failure modes for simple tasks."
        ),
        "keywords": [
            "multi-agent",
            "single-agent",
            "supervisor",
            "orchestration",
            "roles",
            "outperform",
            "compare",
        ],
    },
    {
        "title": "Evaluating and Benchmarking LLM Agents",
        "url": "https://example.org/kb/evaluation",
        "snippet": (
            "Agent evaluation tracks task success rate, latency, token cost, citation/grounding "
            "coverage, and failure rate. Rubric-based LLM-as-judge scoring (0-10) plus offline "
            "datasets of representative queries give a repeatable benchmark to compare "
            "architectures such as single-agent versus multi-agent."
        ),
        "keywords": [
            "evaluation",
            "benchmark",
            "metric",
            "quality",
            "rubric",
            "cost",
            "latency",
            "citation",
        ],
    },
    {
        "title": "Tracing and Observability for LLM Agents",
        "url": "https://example.org/kb/tracing",
        "snippet": (
            "Best practice for tracing agents is to emit a span per step with run_id, agent "
            "name, input/output summaries, latency, token usage, and any error. Tools such as "
            "LangSmith, Langfuse, and OpenTelemetry capture these traces; even a local JSONL "
            "trace is enough to debug routing and reproduce runs."
        ),
        "keywords": [
            "tracing",
            "observability",
            "trace",
            "logging",
            "langsmith",
            "langfuse",
            "opentelemetry",
            "span",
        ],
    },
    {
        "title": "Production Guardrails for Autonomous Agents",
        "url": "https://example.org/kb/guardrails",
        "snippet": (
            "Autonomous research agents can loop indefinitely, hallucinate sources, or explode "
            "in cost. Core guardrails are max-iteration and timeout limits, schema validation of "
            "every agent output, retry-with-fallback, and a deterministic fallback answer that "
            "states its limitations when tools fail."
        ),
        "keywords": [
            "guardrails",
            "risk",
            "autonomous",
            "max",
            "iterations",
            "timeout",
            "fallback",
            "validation",
            "hallucinate",
        ],
    },
    {
        "title": "When Multi-Agent Beats Single-Agent",
        "url": "https://example.org/kb/when-multi-agent",
        "snippet": (
            "Empirically, multi-agent pipelines win on long, multi-part research questions where "
            "a dedicated researcher improves recall and a separate writer improves structure. "
            "For short factual lookups the extra hops mostly add latency and cost without "
            "improving quality."
        ),
        "keywords": [
            "multi-agent",
            "single-agent",
            "outperform",
            "when",
            "research",
            "compare",
            "quality",
        ],
    },
    {
        "title": "Risks of Autonomous Agents in Research Workflows",
        "url": "https://example.org/kb/agent-risks",
        "snippet": (
            "Key risks include hallucinated or fabricated citations, compounding errors across "
            "hand-offs, prompt injection from retrieved content, runaway cost, and lack of "
            "reproducibility. Mitigations are grounding answers in retrieved sources, human "
            "review, and full tracing."
        ),
        "keywords": [
            "risk",
            "autonomous",
            "research",
            "hallucinate",
            "citation",
            "injection",
            "error",
            "workflow",
        ],
    },
]

_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "for",
    "to",
    "in",
    "on",
    "with",
    "how",
    "what",
    "when",
    "why",
    "is",
    "are",
    "write",
    "summary",
    "explain",
    "compare",
    "analyze",
    "word",
    "words",
    "about",
    "best",
    "practices",
    "use",
    "using",
    "research",
}


def _tokenize(text: str) -> list[str]:
    return [
        t for t in re.findall(r"[a-z0-9\-]+", text.lower()) if t not in _STOPWORDS and len(t) > 1
    ]


class SearchClient:
    """Provider-agnostic search client with a local-knowledge-base default."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._use_tavily = self._init_tavily() if self.settings.has_search else False
        self.provider = "tavily" if self._use_tavily else "local-knowledge-base"

    def _init_tavily(self) -> bool:
        try:
            from tavily import TavilyClient  # type: ignore[import-not-found]
        except Exception:  # pragma: no cover - optional dependency
            logger.warning("tavily-python not installed; using local knowledge base")
            return False
        try:
            self._tavily = TavilyClient(api_key=self.settings.tavily_api_key)
            return True
        except Exception as exc:  # pragma: no cover
            logger.warning("failed to init Tavily (%s); using local knowledge base", exc)
            return False

    def search(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        """Return up to ``max_results`` relevant documents, highest score first."""

        if self._use_tavily:
            try:
                return self._search_tavily(query, max_results)
            except Exception as exc:  # pragma: no cover - network dependent
                logger.warning("Tavily search failed (%s); falling back to local KB", exc)
        return self._search_local(query, max_results)

    def _search_tavily(
        self, query: str, max_results: int
    ) -> list[SourceDocument]:  # pragma: no cover
        results = self._tavily.search(query=query, max_results=max_results)
        docs: list[SourceDocument] = []
        for item in results.get("results", []):
            docs.append(
                SourceDocument(
                    title=item.get("title", "untitled"),
                    url=item.get("url"),
                    snippet=item.get("content", ""),
                    source="tavily",
                    score=float(item.get("score", 0.0) or 0.0),
                )
            )
        return docs

    def _search_local(self, query: str, max_results: int) -> list[SourceDocument]:
        query_tokens = set(_tokenize(query))
        scored: list[tuple[float, dict[str, object]]] = []
        for doc in KNOWLEDGE_BASE:
            doc_tokens = set(_tokenize(str(doc["title"]) + " " + str(doc["snippet"])))
            keywords = doc.get("keywords", [])
            if isinstance(keywords, list):
                doc_tokens |= {str(k).lower() for k in keywords}
            overlap = len(query_tokens & doc_tokens)
            if overlap:
                score = overlap / max(len(query_tokens), 1)
                scored.append((score, doc))

        # Always return *something* so downstream agents never starve.
        if not scored:
            scored = [(0.1, doc) for doc in KNOWLEDGE_BASE[:max_results]]

        scored.sort(key=lambda x: x[0], reverse=True)
        docs: list[SourceDocument] = []
        for score, doc in scored[:max_results]:
            docs.append(
                SourceDocument(
                    title=str(doc["title"]),
                    url=str(doc["url"]),
                    snippet=str(doc["snippet"]),
                    source="local-knowledge-base",
                    score=round(min(score, 1.0), 3),
                )
            )
        return docs
