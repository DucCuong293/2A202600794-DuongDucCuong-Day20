"""Supervisor / router.

Deterministic, rule-based routing policy. The supervisor never calls an LLM; it inspects
the shared state and decides which worker runs next, enforcing max-iteration, retry, and
fallback guardrails so the workflow can never loop forever.
"""

from __future__ import annotations

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.config import Settings, get_settings
from multi_agent_research_lab.core.schemas import Route, RouteDecision
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import Tracer


def answer_is_valid(state: ResearchState, min_words: int) -> bool:
    """A final answer is acceptable when it is long enough and grounded in sources."""

    answer = state.final_answer or ""
    long_enough = len(answer.split()) >= min_words
    grounded = bool(state.citations) and ("[" in answer)
    return long_enough and grounded


class SupervisorAgent(BaseAgent):
    """Decides which worker should run next and when to stop."""

    name = "supervisor"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def decide(self, state: ResearchState) -> RouteDecision:
        """Return the next route based on state completeness and guardrails."""

        # --- hard guardrail: never exceed the iteration budget -----------------
        if state.iteration >= state.max_iterations:
            return RouteDecision(
                next=Route.FALLBACK if not state.has_answer else Route.DONE,
                reason=f"iteration budget reached ({state.iteration}/{state.max_iterations})",
            )

        # --- linear pipeline with completeness checks --------------------------
        if not state.has_research:
            return RouteDecision(next=Route.RESEARCHER, reason="no research notes yet")
        if not state.has_analysis:
            return RouteDecision(next=Route.ANALYST, reason="research done, analysis missing")
        if not state.has_answer:
            return RouteDecision(next=Route.WRITER, reason="analysis done, answer missing")

        # --- answer exists: validate, optionally retry the writer --------------
        if answer_is_valid(state, self.settings.min_answer_words):
            return RouteDecision(next=Route.DONE, reason="answer passed validation")

        writer_retries = state.retries.get("writer", 0)
        if writer_retries < self.settings.agent_max_retries:
            return RouteDecision(
                next=Route.WRITER,
                reason=f"answer failed validation; writer retry {writer_retries + 1}",
            )
        return RouteDecision(
            next=Route.DONE,
            reason="answer still weak but retry budget exhausted; accepting with limitations",
        )

    def run(self, state: ResearchState, tracer: Tracer | None = None) -> ResearchState:
        decision = self.decide(state)
        state.record_route(decision.next.value)
        state.add_trace_event(
            "supervisor", {"route": decision.next.value, "reason": decision.reason}
        )
        if tracer is not None:
            tracer.log(
                "supervisor",
                "route",
                route_decision=decision.next.value,
                input_summary=f"iteration={state.iteration} research={state.has_research} "
                f"analysis={state.has_analysis} answer={state.has_answer}",
                output_summary=decision.reason,
            )
        return state
