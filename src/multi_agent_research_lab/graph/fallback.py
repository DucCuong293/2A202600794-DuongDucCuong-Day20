"""Deterministic fallback answer.

Used when the writer cannot produce a valid answer, the LLM/search fail, or the iteration
budget is exhausted. The fallback never fabricates content: it reuses whatever notes and
sources exist and states its limitations explicitly.
"""

from __future__ import annotations

from multi_agent_research_lab.core.state import ResearchState


def fallback_answer(state: ResearchState) -> str:
    query = state.request.query
    lines = [
        f"## {query}",
        "",
        "> Note: this is a guardrail fallback answer produced because the full pipeline could "
        "not complete (see the Limitations section).",
        "",
    ]
    if state.research_notes:
        lines += ["### What we gathered", state.research_notes.strip(), ""]
    if state.analysis_notes:
        lines += ["### Preliminary analysis", state.analysis_notes.strip(), ""]
    if state.citations:
        lines += ["### Sources", *[f"- {c}" for c in state.citations], ""]
    lines += [
        "### Limitations",
        "The answer is incomplete or unvalidated. Reasons may include: search returned no "
        "usable sources, the language model was unavailable, or the iteration/timeout budget "
        "was reached. Treat the above as partial findings and verify before use.",
    ]
    return "\n".join(lines)
