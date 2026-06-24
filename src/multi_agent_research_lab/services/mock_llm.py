"""Deterministic, content-aware mock LLM.

This is *not* a random stub. It parses the structured prompt produced by the agents
(``MODE:`` directive + labelled sections) and assembles a coherent, reproducible answer
from the provided context. The same prompt always yields the same text, which keeps the
test-suite deterministic and lets the lab run end-to-end with zero secrets or network.

Real-provider prompts use the exact same format, so swapping in OpenAI changes only the
prose quality, not the agent contracts.
"""

from __future__ import annotations

import re


def _section(prompt: str, label: str) -> str:
    """Return the body of a ``[LABEL] ... `` section (until the next ``[`` block)."""

    pattern = rf"\[{re.escape(label)}\]\s*\n(.*?)(?=\n\[[A-Z_]+\]|\Z)"
    match = re.search(pattern, prompt, flags=re.DOTALL)
    return match.group(1).strip() if match else ""


def _field(prompt: str, label: str) -> str:
    match = re.search(rf"^{re.escape(label)}:\s*(.+)$", prompt, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


def _parse_sources(prompt: str) -> list[tuple[int, str, str]]:
    """Parse ``[SOURCES]`` lines of the form ``[n] Title — snippet``."""

    block = _section(prompt, "SOURCES")
    sources: list[tuple[int, str, str]] = []
    for line in block.splitlines():
        line = line.strip()
        m = re.match(r"\[(\d+)\]\s*(.+)", line)
        if not m:
            continue
        idx = int(m.group(1))
        body = m.group(2)
        if "—" in body:
            title, snippet = body.split("—", 1)
        elif " - " in body:
            title, snippet = body.split(" - ", 1)
        else:
            title, snippet = body, ""
        sources.append((idx, title.strip(), snippet.strip()))
    return sources


def _bullets(lines: list[str]) -> str:
    return "\n".join(f"- {line}" for line in lines if line)


def _first_sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    parts = re.split(r"(?<=[.!?])\s+", text)
    return parts[0].strip()


def generate_mock_completion(user_prompt: str) -> str:
    mode = _field(user_prompt, "MODE").lower()
    if mode == "researcher":
        return _researcher(user_prompt)
    if mode == "analyst":
        return _analyst(user_prompt)
    if mode == "writer":
        return _writer(user_prompt)
    if mode == "baseline":
        return _baseline(user_prompt)
    # Generic echo-style fallback so the mock never raises.
    return f"[mock] {_first_sentence(user_prompt) or user_prompt[:200]}"


def _researcher(prompt: str) -> str:
    query = _field(prompt, "QUERY")
    sources = _parse_sources(prompt)
    notes = [
        f"Regarding '{query}', {title} reports: {_first_sentence(snippet)} [{idx}]"
        for idx, title, snippet in sources
    ]
    if not notes:
        notes = [f"No external sources retrieved for '{query}'; relying on prior knowledge."]
    header = f"Research notes for: {query}"
    return header + "\n" + _bullets(notes)


def _analyst(prompt: str) -> str:
    query = _field(prompt, "QUERY")
    research = _section(prompt, "RESEARCH_NOTES")
    note_lines = [
        re.sub(r"^[-*]\s*", "", ln).strip()
        for ln in research.splitlines()
        if ln.strip().startswith(("-", "*"))
    ]
    findings = note_lines[:4] or ["Insufficient evidence was gathered to form strong findings."]
    comparison = (
        "Sources broadly agree on the core definitions but emphasise different trade-offs "
        "(maturity, cost, and operational complexity)."
    )
    risks = [
        "Evidence is drawn from a small curated corpus, so coverage may be incomplete.",
        "Some claims lack quantitative benchmarks and should be validated before production use.",
    ]
    outline = [
        "Direct answer / definition",
        "Key findings with citations",
        "Comparison and trade-offs",
        "Risks, limitations, and recommendations",
    ]
    return (
        f"Analysis for: {query}\n\n"
        "Key findings:\n" + _bullets(findings) + "\n\n"
        "Comparison:\n- " + comparison + "\n\n"
        "Risks / limitations:\n" + _bullets(risks) + "\n\n"
        "Recommended answer outline:\n" + _bullets(outline)
    )


def _compose_answer(
    query: str,
    audience: str,
    findings: list[str],
    sources: list[tuple[int, str, str]],
    *,
    limited: bool,
) -> str:
    intro = (
        f"## {query}\n\n"
        f"This answer is written for {audience or 'technical learners'} and synthesises the "
        "retrieved sources with the analyst's structured findings.\n"
    )
    body_lines = []
    for idx, title, snippet in sources:
        point = _first_sentence(snippet) or title
        body_lines.append(f"- **{title}** — {point} [{idx}]")
    body = "### Key points\n" + (
        "\n".join(body_lines) if body_lines else "- (no sources retrieved)"
    )

    synthesis_src = findings or [ln for _, _, ln in sources]
    synthesis = (
        "\n\n### Synthesis\n"
        "Taken together, the evidence indicates that the topic is best understood as a set of "
        "trade-offs rather than a single best answer. "
        + " ".join(_first_sentence(s) for s in synthesis_src[:3])
    )
    citations_line = ", ".join(f"[{idx}]" for idx, _, _ in sources)
    limitations = "\n\n### Limitations\n" + (
        "No external sources were available, so this answer relies on general prior "
        "knowledge and should be verified."
        if limited or not sources
        else f"Findings are limited to the curated corpus ({citations_line}). "
        "Claims without a citation should be treated as background context, not verified fact."
    )
    return intro + "\n" + body + synthesis + limitations


def _writer(prompt: str) -> str:
    query = _field(prompt, "QUERY")
    audience = _field(prompt, "AUDIENCE")
    sources = _parse_sources(prompt)
    analysis = _section(prompt, "ANALYSIS_NOTES")
    findings = [
        re.sub(r"^[-*]\s*", "", ln).strip()
        for ln in analysis.splitlines()
        if ln.strip().startswith(("-", "*"))
    ]
    return _compose_answer(query, audience, findings, sources, limited=not sources)


def _baseline(prompt: str) -> str:
    query = _field(prompt, "QUERY")
    audience = _field(prompt, "AUDIENCE")
    sources = _parse_sources(prompt)
    findings = [_first_sentence(snippet) for _, _, snippet in sources]
    return _compose_answer(query, audience, findings, sources, limited=not sources)
