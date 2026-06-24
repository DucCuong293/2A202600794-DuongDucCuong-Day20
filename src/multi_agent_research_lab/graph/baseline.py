"""Single-agent baseline.

One generalist agent performs research, analysis, and writing in a single pass. It shares
the exact same query, search client, LLM client, state, and accounting as the multi-agent
workflow so the benchmark is apples-to-apples. This is a real implementation, not a stub.
"""

from __future__ import annotations

from time import perf_counter

from multi_agent_research_lab.core.config import Settings, get_settings
from multi_agent_research_lab.core.schemas import RunStatus, SourceDocument
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.graph.fallback import fallback_answer
from multi_agent_research_lab.observability.tracing import Tracer
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.services.search_client import SearchClient

SYSTEM_PROMPT = (
    "You are a single autonomous research agent. In one pass: gather facts from the provided "
    "sources, analyse them, and write a clear, well-structured, cited answer with an explicit "
    "Limitations section. Never fabricate a source."
)


class SingleAgentBaseline:
    """Monolithic researcher+analyst+writer in one LLM call."""

    name = "single-agent-baseline"

    def __init__(
        self,
        llm: LLMClient | None = None,
        search: SearchClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or LLMClient(self.settings)
        self.search = search or SearchClient(self.settings)

    def run(self, state: ResearchState, tracer: Tracer | None = None) -> ResearchState:
        own_tracer = tracer is None
        tracer = tracer or Tracer(state.request.query)
        started = perf_counter()
        query = state.request.query

        try:
            sources: list[SourceDocument] = self.search.search(
                query, max_results=state.request.max_sources
            )
            state.sources = sources
            state.citations = [
                f"[{i + 1}] {d.title}" + (f" — {d.url}" if d.url else "")
                for i, d in enumerate(sources)
            ]
            sources_block = "\n".join(
                f"[{i + 1}] {d.title} — {d.snippet}" for i, d in enumerate(sources)
            )
            user_prompt = (
                f"MODE: baseline\nQUERY: {query}\nAUDIENCE: {state.request.audience}\n\n"
                f"[SOURCES]\n{sources_block}\n\n"
                "Write the complete cited answer now."
            )
            response = self.llm.complete(
                SYSTEM_PROMPT, user_prompt, temperature=self.settings.llm_temperature
            )
            state.record_usage(response.input_tokens, response.output_tokens, response.cost_usd)
            state.final_answer = response.content
            state.status = RunStatus.SUCCESS
            tracer.log(
                self.name,
                "single_pass",
                input_summary=f"query='{query[:60]}', sources={len(sources)}",
                output_summary=f"{len(response.content.split())} words",
                latency_ms=(perf_counter() - started) * 1000,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cost_usd=response.cost_usd,
            )
        except Exception as exc:  # pragma: no cover - defensive guardrail
            state.errors.append(f"baseline: {exc}")
            state.final_answer = fallback_answer(state)
            state.status = RunStatus.FALLBACK
            tracer.log(self.name, "error", error=str(exc))

        state.latency_ms = (perf_counter() - started) * 1000
        if own_tracer:
            tracer.finish(state.status.value)
        return state
