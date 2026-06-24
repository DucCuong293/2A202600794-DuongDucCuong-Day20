"""Base agent contract and shared worker utilities.

``BaseAgent`` is the minimal interface. ``WorkerAgent`` adds dependency injection (LLM +
search clients, settings) and helpers for calling the LLM with usage/cost accounting and
trace logging, so concrete agents stay focused on their role.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from multi_agent_research_lab.core.config import Settings, get_settings
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import Tracer
from multi_agent_research_lab.services.llm_client import LLMClient, LLMResponse
from multi_agent_research_lab.services.search_client import SearchClient


class BaseAgent(ABC):
    """Minimal interface every agent must implement."""

    name: str

    @abstractmethod
    def run(self, state: ResearchState, tracer: Tracer | None = None) -> ResearchState:
        """Read and update shared state, then return it."""


class WorkerAgent(BaseAgent):
    """Concrete base with injected dependencies and LLM/trace helpers."""

    agent_name: AgentName

    def __init__(
        self,
        llm: LLMClient | None = None,
        search: SearchClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._llm = llm
        self._search = search

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = LLMClient(self.settings)
        return self._llm

    @property
    def search(self) -> SearchClient:
        if self._search is None:
            self._search = SearchClient(self.settings)
        return self._search

    def _call_llm(
        self,
        state: ResearchState,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Call the LLM and fold token usage + cost into the shared state."""

        response = self.llm.complete(
            system_prompt, user_prompt, temperature=temperature, max_tokens=max_tokens
        )
        state.record_usage(response.input_tokens, response.output_tokens, response.cost_usd)
        return response

    def _record_result(
        self, state: ResearchState, content: str, metadata: dict[str, object]
    ) -> None:
        state.agent_results.append(
            AgentResult(agent=self.agent_name, content=content, metadata=metadata)
        )
        state.add_trace_event(self.agent_name, metadata)
