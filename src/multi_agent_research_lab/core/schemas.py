"""Public schemas exchanged between CLI, agents, and evaluators."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class AgentName(StrEnum):
    SUPERVISOR = "supervisor"
    RESEARCHER = "researcher"
    ANALYST = "analyst"
    WRITER = "writer"
    CRITIC = "critic"


class RunStatus(StrEnum):
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    FALLBACK = "fallback"


class Route(StrEnum):
    """Possible supervisor decisions."""

    RESEARCHER = "researcher"
    ANALYST = "analyst"
    WRITER = "writer"
    DONE = "done"
    FALLBACK = "fallback"


class ResearchQuery(BaseModel):
    query: str = Field(..., min_length=5)
    max_sources: int = Field(default=5, ge=1, le=20)
    audience: str = "technical learners"


class SourceDocument(BaseModel):
    title: str
    url: str | None = None
    snippet: str
    source: str = "local-knowledge-base"
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentResult(BaseModel):
    agent: AgentName
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


# --- Structured per-agent outputs (stored in trace + agent_results metadata) ---


class RouteDecision(BaseModel):
    next: Route
    reason: str


class ResearcherOutput(BaseModel):
    agent: AgentName = AgentName.RESEARCHER
    search_queries: list[str] = Field(default_factory=list)
    research_notes: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class AnalystOutput(BaseModel):
    agent: AgentName = AgentName.ANALYST
    key_findings: list[str] = Field(default_factory=list)
    comparison: list[str] = Field(default_factory=list)
    risks_or_limitations: list[str] = Field(default_factory=list)
    recommended_answer_outline: list[str] = Field(default_factory=list)


class QualitySelfCheck(BaseModel):
    answers_query: bool = False
    uses_sources: bool = False
    clear_structure: bool = False
    mentions_limitations: bool = False


class WriterOutput(BaseModel):
    agent: AgentName = AgentName.WRITER
    final_answer: str = ""
    citations_used: list[str] = Field(default_factory=list)
    quality_self_check: QualitySelfCheck = Field(default_factory=QualitySelfCheck)


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, input_tokens: int | None, output_tokens: int | None) -> None:
        self.input_tokens += int(input_tokens or 0)
        self.output_tokens += int(output_tokens or 0)


class BenchmarkMetrics(BaseModel):
    run_name: str
    latency_seconds: float
    estimated_cost_usd: float | None = None
    quality_score: float | None = Field(default=None, ge=0, le=10)
    citation_coverage: float | None = Field(default=None, ge=0, le=1)
    total_tokens: int | None = None
    failure_rate: float | None = Field(default=None, ge=0, le=1)
    num_queries: int = 1
    num_failures: int = 0
    status: str = RunStatus.SUCCESS
    notes: str = ""
