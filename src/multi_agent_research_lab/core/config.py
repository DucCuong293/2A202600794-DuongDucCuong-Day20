"""Application configuration.

Keep config small and explicit. Do not read environment variables directly in agents.
All secrets come from the environment / `.env` and are never hard-coded.
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = Field(default="local", validation_alias="APP_ENV")
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")

    # --- LLM provider (OpenAI-compatible) -------------------------------------
    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", validation_alias="OPENAI_MODEL")
    openai_base_url: str | None = Field(default=None, validation_alias="OPENAI_BASE_URL")
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0, validation_alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=900, ge=64, le=8192, validation_alias="LLM_MAX_TOKENS")
    llm_max_retries: int = Field(default=2, ge=0, le=6, validation_alias="LLM_MAX_RETRIES")

    # Token pricing (USD per 1K tokens). Defaults track gpt-4o-mini list pricing.
    cost_per_1k_input: float = Field(default=0.00015, ge=0.0, validation_alias="COST_PER_1K_INPUT")
    cost_per_1k_output: float = Field(default=0.0006, ge=0.0, validation_alias="COST_PER_1K_OUTPUT")

    # --- Tracing providers (optional) -----------------------------------------
    langsmith_api_key: str | None = Field(default=None, validation_alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(
        default="multi-agent-research-lab", validation_alias="LANGSMITH_PROJECT"
    )

    # --- Search provider (optional) -------------------------------------------
    tavily_api_key: str | None = Field(default=None, validation_alias="TAVILY_API_KEY")

    # --- Guardrails -----------------------------------------------------------
    max_iterations: int = Field(default=6, ge=1, le=20, validation_alias="MAX_ITERATIONS")
    timeout_seconds: int = Field(default=60, ge=5, le=600, validation_alias="TIMEOUT_SECONDS")
    agent_max_retries: int = Field(default=2, ge=0, le=5, validation_alias="AGENT_MAX_RETRIES")
    min_answer_words: int = Field(default=120, ge=20, le=2000, validation_alias="MIN_ANSWER_WORDS")

    @property
    def has_llm(self) -> bool:
        """True when a real LLM provider key is configured."""

        return bool(self.openai_api_key)

    @property
    def has_search(self) -> bool:
        """True when a real web-search provider key is configured."""

        return bool(self.tavily_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""

    return Settings()
