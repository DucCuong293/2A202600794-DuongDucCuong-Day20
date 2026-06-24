"""Multi-agent workflow orchestrator.

A supervisor-driven graph: Supervisor -> {Researcher, Analyst, Writer} -> (optional Critic).
Implemented as an explicit, debuggable orchestrator (compatible with the repo skeleton and
fully runnable without the optional LangGraph dependency). ``build()`` returns the graph
spec; ``run()`` executes the supervisor loop with max-iteration, timeout, retry, and
fallback guardrails so the system can never loop forever.
"""

from __future__ import annotations

import logging
from time import perf_counter

from multi_agent_research_lab.agents.analyst import AnalystAgent
from multi_agent_research_lab.agents.critic import CriticAgent
from multi_agent_research_lab.agents.researcher import ResearcherAgent
from multi_agent_research_lab.agents.supervisor import SupervisorAgent, answer_is_valid
from multi_agent_research_lab.agents.writer import WriterAgent
from multi_agent_research_lab.core.config import Settings, get_settings
from multi_agent_research_lab.core.schemas import Route, RunStatus
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.graph.fallback import fallback_answer
from multi_agent_research_lab.observability.tracing import Tracer

logger = logging.getLogger(__name__)


class MultiAgentWorkflow:
    """Builds and runs the multi-agent graph."""

    def __init__(self, settings: Settings | None = None, *, use_critic: bool = True) -> None:
        self.settings = settings or get_settings()
        self.use_critic = use_critic
        self.supervisor = SupervisorAgent(self.settings)
        self.researcher = ResearcherAgent(settings=self.settings)
        self.analyst = AnalystAgent(settings=self.settings)
        self.writer = WriterAgent(settings=self.settings)
        self.critic = CriticAgent(settings=self.settings)

    def build(self) -> dict[str, object]:
        """Return the graph spec (nodes + conditional edges + stop condition)."""

        return {
            "nodes": ["supervisor", "researcher", "analyst", "writer", "critic"],
            "entry": "supervisor",
            "conditional_edges": {
                "supervisor": {
                    Route.RESEARCHER.value: "researcher",
                    Route.ANALYST.value: "analyst",
                    Route.WRITER.value: "writer",
                    Route.DONE.value: "__end__",
                    Route.FALLBACK.value: "__end__",
                },
                "researcher": "supervisor",
                "analyst": "supervisor",
                "writer": "supervisor",
            },
            "stop_condition": "route in {done, fallback} or iteration >= max_iterations",
        }

    def run(self, state: ResearchState, tracer: Tracer | None = None) -> ResearchState:
        own_tracer = tracer is None
        tracer = tracer or Tracer(state.request.query)
        state.max_iterations = self.settings.max_iterations
        state.status = RunStatus.RUNNING
        started = perf_counter()

        workers = {
            Route.RESEARCHER.value: self.researcher,
            Route.ANALYST.value: self.analyst,
            Route.WRITER.value: self.writer,
        }

        final_route = Route.FALLBACK
        try:
            while True:
                # --- timeout guardrail -----------------------------------------
                if (perf_counter() - started) > self.settings.timeout_seconds:
                    state.errors.append("workflow: timeout budget exceeded")
                    tracer.log("workflow", "timeout", error="timeout budget exceeded")
                    final_route = Route.FALLBACK
                    break

                self.supervisor.run(state, tracer)
                route = state.route_history[-1]

                if route in (Route.DONE.value, Route.FALLBACK.value):
                    final_route = Route(route)
                    break

                agent = workers[route]
                try:
                    agent.run(state, tracer)
                except Exception as exc:
                    retries = state.bump_retry(route)
                    state.errors.append(f"{route}: {exc} (retry {retries})")
                    tracer.log(route, "error", error=str(exc))
                    if retries > self.settings.agent_max_retries:
                        tracer.log(route, "give_up", error="retry budget exhausted")
                        final_route = Route.FALLBACK
                        break

            # --- optional critic review ----------------------------------------
            if self.use_critic and state.has_answer:
                self.critic.run(state, tracer)

            # --- finalize status + fallback ------------------------------------
            if final_route == Route.FALLBACK or not state.has_answer:
                if not state.has_answer:
                    state.final_answer = fallback_answer(state)
                state.status = RunStatus.FALLBACK
            elif answer_is_valid(state, self.settings.min_answer_words):
                state.status = RunStatus.SUCCESS
            else:
                # accepted with limitations after retry budget
                state.status = RunStatus.FALLBACK
        except Exception as exc:  # pragma: no cover - defensive
            state.errors.append(f"workflow: {exc}")
            state.final_answer = state.final_answer or fallback_answer(state)
            state.status = RunStatus.FAILED
            tracer.log("workflow", "fatal", error=str(exc))

        state.latency_ms = (perf_counter() - started) * 1000
        tracer.log(
            "workflow",
            "complete",
            output_summary=f"status={state.status.value}, route_history={state.route_history}",
            latency_ms=state.latency_ms,
        )
        if own_tracer:
            tracer.finish(state.status.value)
        return state
