"""Writer agent.

Role: synthesise the final answer from the query, research notes, and analysis. It writes a
clearly structured response, cites the real retrieved sources (never invents them), and adds
an explicit limitations note when grounding is thin. It runs a self-check and, on retry, adds
detail so the answer can pass the supervisor's validation.
"""

from __future__ import annotations

import re
from time import perf_counter

from multi_agent_research_lab.agents.base import WorkerAgent
from multi_agent_research_lab.core.schemas import AgentName, QualitySelfCheck, WriterOutput
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import Tracer

SYSTEM_PROMPT = (
    "You are a precise technical writer. Using ONLY the provided research and analysis, write "
    "a clear, well-structured answer to the user's question. Cite claims with the bracketed "
    "source indices that already appear in the notes. Never fabricate a source. If the "
    "evidence is thin, say so in an explicit Limitations section."
)


def _used_citations(answer: str, citations: list[str]) -> list[str]:
    """Return the citation entries whose index actually appears in the answer."""

    used = []
    for cite in citations:
        m = re.match(r"\[(\d+)\]", cite)
        if m and f"[{m.group(1)}]" in answer:
            used.append(cite)
    return used


class WriterAgent(WorkerAgent):
    """Produces the final answer from research and analysis notes."""

    name = "writer"
    agent_name = AgentName.WRITER

    def run(self, state: ResearchState, tracer: Tracer | None = None) -> ResearchState:
        started = perf_counter()
        attempt = state.bump_retry("writer")
        query = state.request.query

        sources_block = "\n".join(
            f"[{i + 1}] {d.title} — {d.snippet}" for i, d in enumerate(state.sources)
        )
        retry_hint = (
            "\nThis is a retry: expand each section with more detail and make sure every key "
            "claim carries a [n] citation."
            if attempt > 1
            else ""
        )
        user_prompt = (
            f"MODE: writer\nQUERY: {query}\nAUDIENCE: {state.request.audience}\n\n"
            f"[RESEARCH_NOTES]\n{state.research_notes or ''}\n\n"
            f"[ANALYSIS_NOTES]\n{state.analysis_notes or ''}\n\n"
            f"[SOURCES]\n{sources_block}\n{retry_hint}"
        )
        response = self._call_llm(
            state,
            SYSTEM_PROMPT,
            user_prompt,
            temperature=0.4,
            max_tokens=self.settings.llm_max_tokens,
        )
        answer = response.content
        citations_used = _used_citations(answer, state.citations)

        self_check = QualitySelfCheck(
            answers_query=len(answer.split()) >= 40,
            uses_sources=bool(citations_used),
            clear_structure=("#" in answer or "\n-" in answer),
            mentions_limitations="limitation" in answer.lower(),
        )
        state.final_answer = answer

        output = WriterOutput(
            final_answer=answer,
            citations_used=citations_used,
            quality_self_check=self_check,
        )

        latency_ms = (perf_counter() - started) * 1000
        self._record_result(state, answer, output.model_dump())
        if tracer is not None:
            tracer.log(
                self.name,
                "write",
                input_summary=f"attempt={attempt}, sources={len(state.sources)}",
                output_summary=f"{len(answer.split())} words, "
                f"{len(citations_used)} citations, checks={self_check.model_dump()}",
                latency_ms=latency_ms,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cost_usd=response.cost_usd,
            )
        return state
