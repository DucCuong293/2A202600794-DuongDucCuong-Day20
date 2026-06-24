"""Analyst agent.

Role: turn raw research notes into structured insight. It groups information by theme,
extracts the key findings, flags contradictions / weak evidence, and produces an outline
for the Writer. It does NOT write the final answer.
"""

from __future__ import annotations

import re
from time import perf_counter

from multi_agent_research_lab.agents.base import WorkerAgent
from multi_agent_research_lab.core.schemas import AgentName, AnalystOutput
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import Tracer

SYSTEM_PROMPT = (
    "You are a critical analyst. Given research notes, identify the key findings, compare "
    "viewpoints, flag contradictions or missing evidence, and propose an outline for a "
    "writer. Preserve the bracketed citation indices. Do NOT write the final answer."
)


_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*\S)\s*$")
_HEADER_CHARS = "#*_: \t"


def _clean_header(line: str) -> str:
    """Normalise a possible header line: strip markdown bold/heading marks and trailing ':'."""

    return line.strip().strip(_HEADER_CHARS).lower()


def _is_header_like(line: str) -> bool:
    """True if a non-bullet line looks like a new section header."""

    s = line.strip()
    return s.startswith("#") or (s.startswith("**") and s.endswith("**")) or s.endswith(":")


def _extract_bullets(text: str, header: str) -> list[str]:
    """Extract list items under a section header, robust to real-LLM formatting.

    Handles ``- ``/``* ``/``• `` bullets and ``1.``/``2)`` numbered lists, headers wrapped in
    markdown (``**Key findings:**``, ``### Key findings``). Anchoring to a header *line* avoids
    false matches when the header word also appears inside an item (e.g. a citation titled
    "Risks of ...").
    """

    header_norm = header.lower()
    bullets: list[str] = []
    capturing = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        bullet_match = _BULLET_RE.match(raw)
        if not capturing:
            if bullet_match is None and _clean_header(line).startswith(header_norm):
                capturing = True
            continue
        if bullet_match is not None:
            bullets.append(bullet_match.group(1).strip())
        elif _is_header_like(line):
            break  # reached the next section header
    return bullets


class AnalystAgent(WorkerAgent):
    """Turns research notes into structured insights."""

    name = "analyst"
    agent_name = AgentName.ANALYST

    def run(self, state: ResearchState, tracer: Tracer | None = None) -> ResearchState:
        started = perf_counter()
        query = state.request.query
        research = state.research_notes or "(no research notes available)"

        user_prompt = (
            f"MODE: analyst\nQUERY: {query}\n\n[RESEARCH_NOTES]\n{research}\n\n"
            "Return: key findings, comparison, risks/limitations, and a recommended outline."
        )
        response = self._call_llm(state, SYSTEM_PROMPT, user_prompt)
        state.analysis_notes = response.content

        output = AnalystOutput(
            key_findings=_extract_bullets(response.content, "Key findings"),
            comparison=_extract_bullets(response.content, "Comparison"),
            risks_or_limitations=_extract_bullets(response.content, "Risks"),
            recommended_answer_outline=_extract_bullets(
                response.content, "Recommended answer outline"
            ),
        )

        latency_ms = (perf_counter() - started) * 1000
        self._record_result(state, response.content, output.model_dump())
        if tracer is not None:
            tracer.log(
                self.name,
                "analyze",
                input_summary=f"research_notes={len(research.split())} words",
                output_summary=f"{len(output.key_findings)} findings, "
                f"{len(output.risks_or_limitations)} risks",
                latency_ms=latency_ms,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cost_usd=response.cost_usd,
            )
        return state
