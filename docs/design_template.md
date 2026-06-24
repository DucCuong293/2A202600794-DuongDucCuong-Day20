# Design — Multi-Agent Research System

## Problem

Trả lời một câu hỏi nghiên cứu dài (vd. *"Research GraphRAG state-of-the-art and write a
500-word summary"*): hệ thống phải tìm/tham khảo thông tin, phân tích, tổng hợp và viết câu
trả lời cuối có trích dẫn nguồn. Cần so sánh single-agent baseline vs multi-agent workflow.

## Why multi-agent?

Một agent làm tất cả trong một lần dễ bị: (1) thiếu separation of concerns → khó debug, (2)
không có vòng validate/critic nội bộ → answer yếu không được phát hiện, (3) recall thấp vì chỉ
một lượt tìm kiếm. Tách role cho phép Researcher tối đa recall, Analyst tổng hợp insight,
Writer tập trung cấu trúc + grounding, và Supervisor enforce guardrails. (Đánh đổi: chi phí
token/latency cao hơn — xem benchmark.)

## Agent roles

| Agent | Responsibility | Input | Output | Failure mode |
|---|---|---|---|---|
| Supervisor | Quyết định worker kế tiếp / stop, enforce guardrails | `ResearchState` | `RouteDecision` + `route_history` | Loop vô hạn → chặn bởi `max_iterations`/`timeout` |
| Researcher | Tìm nguồn, viết research notes, bắt citations (không phân tích sâu) | `query` | `sources`, `research_notes`, `citations` | Search rỗng → local KB fallback |
| Analyst | Nhóm theme, key findings, comparison, risks, outline (không viết answer) | `research_notes` | `analysis_notes` | Notes thiếu → "insufficient evidence" |
| Writer | Tổng hợp final answer có cấu trúc + citation thật + limitations | research + analysis | `final_answer`, `citations_used`, self-check | Answer ngắn/thiếu citation → supervisor retry |
| Critic (optional) | Kiểm tra citation coverage, flag citation ảo | `final_answer` | warnings + coverage | Chỉ cảnh báo, không block |

## Shared state (`core/state.py` → `ResearchState`)

| Field | Lý do |
|---|---|
| `request` (`ResearchQuery`) | query gốc + audience + max_sources |
| `iteration`, `max_iterations`, `route_history`, `retries` | điều khiển + guardrail + debug routing |
| `sources`, `research_notes` | output Researcher, để Analyst/Writer dùng |
| `analysis_notes` | output Analyst, để Writer dùng |
| `final_answer`, `citations` | kết quả + nguồn để grounding |
| `agent_results`, `trace`, `errors` | audit từng bước + lỗi |
| `token_usage`, `cost_estimate`, `latency_ms` | accounting cho benchmark |
| `status` (`running/success/failed/fallback`) | kết cục để báo cáo failure rate |

State là **single source of truth** → handoff không mất context, debug chỉ cần đọc state.

## Routing policy (`agents/supervisor.py`)

```text
iteration >= max_iterations            -> done (nếu có answer) | fallback
no research_notes                      -> researcher
research_notes & no analysis_notes     -> analyst
analysis_notes & no final_answer       -> writer
final_answer valid (đủ dài + grounded) -> done
final_answer invalid & retry < N       -> writer (retry)
final_answer invalid & retry >= N      -> done (accept with limitations)
```

## Guardrails

- **Max iterations**: `MAX_ITERATIONS` (mặc định 6) — supervisor stop khi vượt.
- **Timeout**: `TIMEOUT_SECONDS` — workflow loop kiểm tra wall-clock, vượt → fallback.
- **Retry**: `AGENT_MAX_RETRIES` cho writer + worker exception; LLM retry exponential trong client.
- **Fallback**: search rỗng → local KB; LLM lỗi → mock deterministic; answer fail → fallback answer có Limitations.
- **Validation**: schema Pydantic cho mọi I/O; `answer_is_valid` (đủ `MIN_ANSWER_WORDS` + có citation); Critic check citation ảo.

## Benchmark plan (`evaluation/benchmark.py`)

5 query (xem `DEFAULT_QUERIES`). Metric mỗi kiến trúc: latency (wall-clock), cost (token×giá),
quality (rubric 0-10 deterministic), citation coverage, failure rate. Expected: multi-agent
grounding ≥ baseline nhưng tốn ~3× token/latency → chỉ đáng dùng cho câu hỏi dài, phân tách
được. Report: `reports/benchmark_report.md`.
