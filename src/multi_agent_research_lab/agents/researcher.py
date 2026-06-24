"""Researcher agent.

Role: gather information only. It expands the query into a few search queries, calls the
search client, captures sources + citations, and writes concise research notes. It does not
analyse deeply or write the final answer.
"""

from __future__ import annotations

from time import perf_counter

from multi_agent_research_lab.agents.base import WorkerAgent
from multi_agent_research_lab.core.schemas import AgentName, ResearcherOutput, SourceDocument
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import Tracer

SYSTEM_PROMPT = (
    "You are a meticulous research assistant. Collect and summarise relevant facts from the "
    "provided sources. Cite every claim with the bracketed source index. Do NOT analyse "
    "deeply or write a final answer; only gather and condense information."
)


def _build_search_queries(query: str) -> list[str]:
    """Derive a small, focused set of search queries from the user's question."""

    base = query.strip().rstrip(".")
    queries = [base]
    lowered = base.lower()
    if "compare" in lowered or " vs " in lowered or "versus" in lowered:
        queries.append(f"{base} trade-offs and benchmarks")
    if "risk" in lowered:
        queries.append(f"{base} mitigations and best practices")
    queries.append(f"{base} best practices state of the art")
    # de-dup while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for q in queries:
        if q not in seen:
            seen.add(q)
            unique.append(q)
    # Cap at 2 sub-queries: enough to lift recall vs the single-agent baseline while
    # keeping real web-search latency bounded.
    return unique[:2]


class ResearcherAgent(WorkerAgent):
    """Collects sources and creates concise research notes."""

    name = "researcher"
    agent_name = AgentName.RESEARCHER

    def run(self, state: ResearchState, tracer: Tracer | None = None) -> ResearchState:
        started = perf_counter()
        query = state.request.query
        search_queries = _build_search_queries(query)

        # --- retrieve & de-duplicate sources -----------------------------------
        collected: dict[str, SourceDocument] = {}
        for sq in search_queries:
            for doc in self.search.search(sq, max_results=state.request.max_sources):
                collected.setdefault(doc.title, doc)
        sources = sorted(collected.values(), key=lambda d: d.score, reverse=True)
        sources = sources[: state.request.max_sources]
        state.sources = sources
        state.citations = [
            f"[{i + 1}] {d.title}" + (f" — {d.url}" if d.url else "") for i, d in enumerate(sources)
        ]

        # --- condense into research notes via the LLM --------------------------
        sources_block = "\n".join(
            f"[{i + 1}] {d.title} — {d.snippet}" for i, d in enumerate(sources)
        )
        user_prompt = (
            f"MODE: researcher\nQUERY: {query}\n\n[SOURCES]\n{sources_block}\n\n"
            "Produce concise, cited research notes (one bullet per source)."
        )
        response = self._call_llm(state, SYSTEM_PROMPT, user_prompt)
        state.research_notes = response.content

        confidence = round(sum(d.score for d in sources) / len(sources), 3) if sources else 0.0
        output = ResearcherOutput(
            search_queries=search_queries,
            research_notes=[
                ln.strip("- ").strip()
                for ln in response.content.splitlines()
                if ln.strip().startswith("-")
            ],
            sources=[d.title for d in sources],
            confidence=confidence,
        )

        latency_ms = (perf_counter() - started) * 1000
        self._record_result(state, response.content, output.model_dump())
        if tracer is not None:
            tracer.log(
                self.name,
                "research",
                input_summary=f"queries={search_queries}",
                output_summary=f"{len(sources)} sources, confidence={confidence}",
                latency_ms=latency_ms,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cost_usd=response.cost_usd,
            )
        return state
