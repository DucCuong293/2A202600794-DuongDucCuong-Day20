"""Optional critic agent.

Role: lightweight, deterministic fact/grounding check over the final answer. It does not
call an LLM; it verifies citation coverage and flags potentially ungrounded claims so the
result is auditable. Appends findings to ``state.errors`` only as warnings (never blocks).
"""

from __future__ import annotations

import re

from multi_agent_research_lab.agents.base import WorkerAgent
from multi_agent_research_lab.core.schemas import AgentName
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import Tracer


def citation_coverage(answer: str, num_sources: int) -> float:
    """Fraction of key claims (paragraphs/bullets) that carry a [n] citation."""

    if not answer:
        return 0.0
    claims = [
        ln
        for ln in answer.splitlines()
        if ln.strip() and not ln.strip().startswith("#") and len(ln.split()) > 6
    ]
    if not claims:
        return 0.0
    cited = sum(1 for c in claims if re.search(r"\[\d+\]", c))
    return round(cited / len(claims), 3)


class CriticAgent(WorkerAgent):
    """Optional fact-checking and safety-review agent."""

    name = "critic"
    agent_name = AgentName.CRITIC

    def run(self, state: ResearchState, tracer: Tracer | None = None) -> ResearchState:
        answer = state.final_answer or ""
        coverage = citation_coverage(answer, len(state.sources))

        # Detect citation indices that point to a non-existent source (hallucination guard).
        used_idx = {int(m) for m in re.findall(r"\[(\d+)\]", answer)}
        valid_idx = set(range(1, len(state.sources) + 1))
        invalid = sorted(used_idx - valid_idx)

        warnings: list[str] = []
        if coverage < 0.5:
            warnings.append(f"low citation coverage ({coverage})")
        if invalid:
            warnings.append(f"answer references unknown sources {invalid}")
        for w in warnings:
            state.errors.append(f"critic: {w}")

        metadata = {
            "citation_coverage": coverage,
            "invalid_citations": invalid,
            "warnings": warnings,
        }
        self._record_result(state, f"citation_coverage={coverage}", metadata)
        if tracer is not None:
            tracer.log(
                self.name,
                "review",
                input_summary=f"answer={len(answer.split())} words",
                output_summary=f"coverage={coverage}, warnings={warnings}",
                error="; ".join(warnings) or None,
            )
        return state
