"""Shared state for the multi-agent workflow.

The single source of truth handed between agents. It is intentionally rich so that
hand-offs never lose context and a run can be fully debugged from the state alone.
"""

from typing import Any

from pydantic import BaseModel, Field

from multi_agent_research_lab.core.schemas import (
    AgentResult,
    ResearchQuery,
    RunStatus,
    SourceDocument,
    TokenUsage,
)


class ResearchState(BaseModel):
    """Single source of truth passed through the workflow."""

    request: ResearchQuery

    # --- control / routing ----------------------------------------------------
    iteration: int = 0
    max_iterations: int = 6
    route_history: list[str] = Field(default_factory=list)
    retries: dict[str, int] = Field(default_factory=dict)
    status: RunStatus = RunStatus.RUNNING

    # --- working memory produced by the agents --------------------------------
    sources: list[SourceDocument] = Field(default_factory=list)
    research_notes: str | None = None
    analysis_notes: str | None = None
    final_answer: str | None = None
    citations: list[str] = Field(default_factory=list)

    # --- observability / accounting -------------------------------------------
    agent_results: list[AgentResult] = Field(default_factory=list)
    trace: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_estimate: float = 0.0
    latency_ms: float = 0.0

    # ------------------------------------------------------------------ helpers
    def record_route(self, route: str) -> None:
        self.route_history.append(route)
        self.iteration += 1

    def add_trace_event(self, name: str, payload: dict[str, Any]) -> None:
        self.trace.append({"name": name, "payload": payload})

    def bump_retry(self, agent: str) -> int:
        self.retries[agent] = self.retries.get(agent, 0) + 1
        return self.retries[agent]

    def record_usage(
        self, input_tokens: int | None, output_tokens: int | None, cost_usd: float | None
    ) -> None:
        self.token_usage.add(input_tokens, output_tokens)
        self.cost_estimate += float(cost_usd or 0.0)

    @property
    def has_research(self) -> bool:
        return bool(self.research_notes and self.research_notes.strip())

    @property
    def has_analysis(self) -> bool:
        return bool(self.analysis_notes and self.analysis_notes.strip())

    @property
    def has_answer(self) -> bool:
        return bool(self.final_answer and self.final_answer.strip())
