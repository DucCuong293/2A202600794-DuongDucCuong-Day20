"""LLM client abstraction.

Production note: agents depend on this interface instead of importing an SDK directly.
Retry, timeout, token accounting, and provider selection all live here.

Provider selection:
  * If ``OPENAI_API_KEY`` is set and the ``openai`` package is importable, calls a real
    OpenAI-compatible chat completion endpoint.
  * Otherwise (or if every retry fails) it falls back to a deterministic mock so that the
    lab, the CLI, and the test-suite always run without network access or secrets.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from multi_agent_research_lab.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMResponse:
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    model: str = "mock"
    provider: str = "mock"


def _estimate_tokens(text: str) -> int:
    """Cheap token estimate (~1.3 tokens / word) used for the mock provider."""

    words = len(text.split())
    return max(1, int(words * 1.3))


class LLMClient:
    """Provider-agnostic LLM client with a deterministic mock fallback."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client: Any = None
        self._use_real = False
        self.langsmith_enabled = False
        if self.settings.has_llm:
            self._use_real = self._init_openai()
        self.provider = "openai" if self._use_real else "mock"

    # ------------------------------------------------------------------ provider
    def _init_openai(self) -> bool:
        try:
            from openai import OpenAI
        except Exception:  # pragma: no cover - depends on optional extra
            logger.warning("openai package not installed; falling back to mock LLM")
            return False
        try:
            client = OpenAI(
                api_key=self.settings.openai_api_key,
                base_url=self.settings.openai_base_url,
                timeout=float(self.settings.timeout_seconds),
                max_retries=0,  # we handle retries ourselves
            )
            self._client = self._maybe_wrap_langsmith(client)
            return True
        except Exception as exc:  # pragma: no cover - misconfiguration
            logger.warning("failed to init OpenAI client (%s); using mock LLM", exc)
            return False

    def _maybe_wrap_langsmith(self, client: object) -> object:
        """Wrap the OpenAI client so every call is traced to LangSmith, if configured.

        ``langsmith`` reads credentials from the process environment, so we mirror the
        relevant settings into ``os.environ`` (kept out of the code/repo).
        """

        if not self.settings.langsmith_api_key:
            return client
        try:
            import os

            from langsmith.wrappers import wrap_openai

            os.environ.setdefault("LANGSMITH_API_KEY", self.settings.langsmith_api_key)
            os.environ.setdefault("LANGSMITH_PROJECT", self.settings.langsmith_project)
            os.environ.setdefault("LANGSMITH_TRACING", "true")
            wrapped = wrap_openai(client)
            self.langsmith_enabled = True
            logger.info("LangSmith tracing enabled (project=%s)", self.settings.langsmith_project)
            return wrapped
        except Exception as exc:  # pragma: no cover - optional dependency
            logger.warning("LangSmith wrap failed (%s); continuing without it", exc)
            return client

    # --------------------------------------------------------------------- public
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Return a model completion with usage + cost accounting.

        Falls back to a deterministic mock on any provider error so callers never crash.
        """

        temperature = self.settings.llm_temperature if temperature is None else temperature
        max_tokens = self.settings.llm_max_tokens if max_tokens is None else max_tokens

        if self._use_real:
            try:
                return self._complete_openai(system_prompt, user_prompt, temperature, max_tokens)
            except Exception as exc:  # pragma: no cover - network dependent
                logger.warning("LLM call failed after retries (%s); using mock fallback", exc)
        return self._complete_mock(system_prompt, user_prompt)

    # --------------------------------------------------------------------- openai
    def _complete_openai(
        self, system_prompt: str, user_prompt: str, temperature: float, max_tokens: int
    ) -> LLMResponse:  # pragma: no cover - requires network + key
        from tenacity import retry, stop_after_attempt, wait_exponential

        @retry(
            stop=stop_after_attempt(self.settings.llm_max_retries + 1),
            # Cap high enough to ride out provider rate-limits (e.g. Groq 429 "retry in ~15s")
            # before giving up and using the mock fallback.
            wait=wait_exponential(multiplier=1, min=1, max=20),
            reraise=True,
        )
        def _call() -> Any:
            assert self._client is not None
            return self._client.chat.completions.create(
                model=self.settings.openai_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )

        resp = _call()
        choice = resp.choices[0]
        content = (choice.message.content or "").strip()
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", None) if usage else None
        out_tok = getattr(usage, "completion_tokens", None) if usage else None
        cost = self._estimate_cost(in_tok, out_tok)
        return LLMResponse(
            content=content,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            model=self.settings.openai_model,
            provider="openai",
        )

    # ----------------------------------------------------------------------- mock
    def _complete_mock(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Deterministic, content-aware mock.

        The mock reads a ``MODE:`` directive embedded by each agent prompt and assembles a
        sensible, reproducible response from the context the agent provided. Because it is
        deterministic it is also ideal for unit tests.
        """

        from multi_agent_research_lab.services.mock_llm import generate_mock_completion

        content = generate_mock_completion(user_prompt)
        in_tok = _estimate_tokens(system_prompt + user_prompt)
        out_tok = _estimate_tokens(content)
        return LLMResponse(
            content=content,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=self._estimate_cost(in_tok, out_tok),
            model="mock-deterministic",
            provider="mock",
        )

    # ----------------------------------------------------------------------- cost
    def _estimate_cost(self, in_tok: int | None, out_tok: int | None) -> float:
        cost = 0.0
        if in_tok:
            cost += (in_tok / 1000.0) * self.settings.cost_per_1k_input
        if out_tok:
            cost += (out_tok / 1000.0) * self.settings.cost_per_1k_output
        return round(cost, 8)
