# Lab 20: Multi-Agent Research System

**Học viên:** Dương Đức Cường
**MSSV:** 2A202600794

Bài lab **Multi-Agent Systems**: xây dựng hệ thống nghiên cứu gồm **Supervisor + Researcher + Analyst + Writer** và benchmark với single-agent baseline.

> Mục tiêu của repo này là cung cấp **production-grade skeleton** để học viên phát triển code cá nhân. Các phần logic quan trọng được để ở dạng `TODO` để học viên tự triển khai.

## Learning outcomes

Sau 2 giờ lab, học viên cần có thể:

1. Thiết kế role rõ ràng cho nhiều agent.
2. Xây dựng shared state đủ thông tin cho handoff.
3. Thêm guardrail tối thiểu: max iterations, timeout, retry/fallback, validation.
4. Trace được luồng chạy và giải thích agent nào làm gì.
5. Benchmark single-agent vs multi-agent theo quality, latency, cost.

## Architecture mục tiêu

```text
User Query
   |
   v
Supervisor / Router
   |------> Researcher Agent  -> research_notes
   |------> Analyst Agent     -> analysis_notes
   |------> Writer Agent      -> final_answer
   |
   v
Trace + Benchmark Report
```

## Cấu trúc repo

```text
.
├── src/multi_agent_research_lab/
│   ├── agents/              # Agent interfaces + skeletons
│   ├── core/                # Config, state, schemas, errors
│   ├── graph/               # LangGraph workflow skeleton
│   ├── services/            # LLM, search, storage clients
│   ├── evaluation/          # Benchmark/evaluation skeleton
│   ├── observability/       # Logging/tracing hooks
│   └── cli.py               # CLI entrypoint
├── configs/                 # YAML configs for lab variants
├── docs/                    # Lab guide, rubric, design notes
├── tests/                   # Unit tests for skeleton behavior
├── notebooks/               # Optional notebook entrypoint
├── scripts/                 # Helper scripts
├── .env.example             # Environment variables template
├── pyproject.toml           # Python project config
├── Dockerfile               # Containerized dev/runtime
└── Makefile                 # Common commands
```

## Quickstart

### 1. Tạo môi trường

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -e ".[dev]"          # core + dev tools, runs fully offline via the mock provider
# pip install -e ".[dev,llm]"    # add openai/langgraph extras for real-provider runs
cp .env.example .env
```

> **Chạy được không cần secret.** Nếu thiếu `OPENAI_API_KEY`, LLM client tự fallback sang
> mock deterministic; nếu thiếu `TAVILY_API_KEY`, search dùng local knowledge base. Điền key
> vào `.env` để chuyển sang provider thật — không cần sửa code.

### 2. Cấu hình API keys (tùy chọn)

Mở `.env` và điền key nếu muốn dùng provider thật.

```bash
OPENAI_API_KEY=...      # bỏ trống = dùng mock
OPENAI_MODEL=gpt-4o-mini
# optional
LANGSMITH_API_KEY=...
TAVILY_API_KEY=...      # bỏ trống = dùng local knowledge base
```

### 3. Chạy smoke test

```bash
make test
python -m multi_agent_research_lab.cli --help
```

### 4. Chạy single-agent baseline

```bash
python -m multi_agent_research_lab.cli baseline \
  --query "Research GraphRAG state-of-the-art and write a 500-word summary"
```

In ra final answer + bảng tóm tắt (status, route, tokens, cost, latency) và đường dẫn trace.

### 5. Chạy multi-agent workflow

```bash
python -m multi_agent_research_lab.cli multi-agent \
  --query "Research GraphRAG state-of-the-art and write a 500-word summary"
```

Supervisor điều phối Researcher → Analyst → Writer (+ Critic), có validation/retry/fallback.

### 6. Chạy benchmark single-agent vs multi-agent

```bash
python -m multi_agent_research_lab.cli benchmark
```

Tạo `reports/benchmark_report.md` và các trace JSONL trong `reports/traces/`.

## Trạng thái implement (đã hoàn thành)

Tất cả `TODO(student)` quan trọng trong code đã được triển khai:

- `services/llm_client.py` — OpenAI-compatible client + retry/timeout + token/cost + **mock fallback**.
- `services/search_client.py` — Tavily hoặc **local knowledge base** với keyword scoring.
- `core/state.py`, `core/schemas.py` — shared `ResearchState` + Pydantic schema cho mọi I/O.
- `agents/{supervisor,researcher,analyst,writer,critic}.py` — role rõ ràng, không overlap.
- `graph/workflow.py` + `graph/baseline.py` — orchestrator supervisor-loop + single-agent baseline.
- `observability/tracing.py` — `Tracer` ghi JSONL per-step + console log.
- `evaluation/benchmark.py` + `report.py` — metric latency/cost/quality/citation/failure + report.

## Milestones trong 2 giờ lab

| Thời lượng | Milestone | File gợi ý |
|---:|---|---|
| 0-15' | Setup, chạy baseline skeleton | `cli.py`, `services/llm_client.py` |
| 15-45' | Build Supervisor / router | `agents/supervisor.py`, `graph/workflow.py` |
| 45-75' | Thêm Researcher, Analyst, Writer | `agents/*.py`, `core/state.py` |
| 75-95' | Trace + benchmark single vs multi | `observability/tracing.py`, `evaluation/benchmark.py` |
| 95-115' | Peer review theo rubric | `docs/peer_review_rubric.md` |
| 115-120' | Exit ticket | `docs/lab_guide.md` |

## Quy ước production trong repo

- Tách rõ `agents`, `services`, `core`, `graph`, `evaluation`, `observability`.
- Không hard-code API key trong code.
- Tất cả input/output chính dùng Pydantic schema.
- Có type hints, linting, formatting, unit test tối thiểu.
- Có logging/tracing hook ngay từ đầu.
- Không để agent chạy vô hạn: dùng `max_iterations`, `timeout_seconds`.
- Có benchmark report thay vì chỉ demo output đẹp.

## Mapping yêu cầu → implementation

Các `TODO(student)` trong code đã được giải quyết (chỉ còn placeholder hướng dẫn trong `docs/`):

1. LLM client → `services/llm_client.py` (`LLMClient`, mock fallback).
2. Search client / mock source → `services/search_client.py` (`SearchClient`, `KNOWLEDGE_BASE`).
3. Routing decision → `agents/supervisor.py` (`SupervisorAgent.decide`).
4. Worker agents → `agents/{researcher,analyst,writer,critic}.py`.
5. Workflow orchestrator → `graph/workflow.py` (`MultiAgentWorkflow`) + baseline `graph/baseline.py`.
6. Tracing → `observability/tracing.py` (`Tracer`, JSONL); hook LangSmith/Langfuse qua `trace_span`.
7. Benchmark report → `evaluation/benchmark.py` + `evaluation/report.py`.

```bash
# tests + quality gates
make test && make lint && make typecheck
```

## Deliverables

Học viên nộp:

1. GitHub repo cá nhân.
2. Screenshot trace hoặc link trace.
3. `reports/benchmark_report.md` so sánh single vs multi-agent.
4. Một đoạn giải thích failure mode và cách fix.

## References

- Anthropic: Building effective agents — https://www.anthropic.com/engineering/building-effective-agents
- OpenAI Agents SDK orchestration/handoffs — https://developers.openai.com/api/docs/guides/agents/orchestration
- LangGraph concepts — https://langchain-ai.github.io/langgraph/concepts/
- LangSmith tracing — https://docs.smith.langchain.com/
- Langfuse tracing — https://langfuse.com/docs
