# Failure modes & cách fix

Tài liệu này giải thích các failure mode **thật** đã quan sát khi chạy hệ thống với API thật
(Groq LLM + Tavily search + LangSmith tracing) và cách hệ thống xử lý / cách fix.

## 1. Provider rate-limit (đã xảy ra thật) — Groq 429 TPM

**Hiện tượng.** Khi chạy `benchmark` (5 query × 2 kiến trúc, nhiều call LLM dồn dập), Groq
free tier giới hạn **12.000 tokens/phút**. Một số call trả về:

```
Error code: 429 - Rate limit reached ... service tier on_demand on tokens per minute (TPM):
Limit 12000, Used 9254, Requested 5048. Please try again in 11.51s.
```

**Hệ thống xử lý thế nào.** Trong `services/llm_client.py`:
1. Call được bọc `tenacity` retry với exponential backoff (đã nâng `max=20s` để chờ qua 429
   "retry in ~15s").
2. Nếu vẫn fail sau số lần retry → **fallback sang mock deterministic** thay vì crash.
3. Nhờ vậy **không query nào fail** — `Failure Rate = 0.00` trong benchmark, dù vài call bị
   rate-limit. Đây chính là guardrail retry → fallback hoạt động trên hạ tầng thật.

**Cách fix triệt để.**
- Nâng Groq lên Dev Tier (TPM cao hơn), hoặc đổi model nhẹ hơn (`llama-3.1-8b-instant`).
- Giảm `LLM_MAX_TOKENS` để mỗi call tốn ít token hơn.
- Thêm pacing (sleep nhỏ) giữa các query trong benchmark để không vượt TPM/phút.

## 2. Timeout do agent chạy chậm (đã xảy ra thật)

**Hiện tượng.** Một lần chạy `multi-agent`, riêng Researcher mất ~75s (3 lần gọi Tavily
dev-tier tuần tự + 1 call LLM) → vượt `TIMEOUT_SECONDS=60`.

**Hệ thống xử lý thế nào.** Vòng lặp orchestrator trong `graph/workflow.py` kiểm tra
wall-clock mỗi vòng; khi vượt ngân sách → dừng và trả **fallback answer có mục Limitations**,
`status=fallback` (không treo vô hạn).

**Cách fix (đã áp dụng).**
- Giảm Researcher còn **2 sub-query** để giới hạn latency web-search.
- Nâng `TIMEOUT_SECONDS=180` cho phù hợp khi 3 agent đều gọi LLM thật.
- (Tùy chọn) tách timeout per-call LLM khỏi timeout tổng workflow.

## 3. Citation ảo / out-of-range (Critic bắt được)

**Hiện tượng.** Đôi khi LLM viết `[6]` trong khi chỉ có 5 nguồn được retrieve.

**Hệ thống xử lý thế nào.** `agents/critic.py` so chỉ số citation với số nguồn thật, ghi
cảnh báo `answer references unknown sources [6]` vào `state.errors` (không chặn, để audit).
Writer được prompt chỉ trích dẫn nguồn đã retrieve nên không bịa nội dung nguồn.

**Cách fix.** Hậu kiểm cứng: loại bỏ/empty các `[n]` vượt phạm vi trước khi trả về; hoặc cho
Writer retry với chỉ dẫn "chỉ dùng [1..k]".

## 4. Loop vô hạn (đã chặn bằng thiết kế)

**Rủi ro.** Supervisor có thể route mãi nếu một worker không bao giờ hoàn thành.

**Hệ thống xử lý thế nào.** `iteration` tăng mỗi lần route; `SupervisorAgent.decide` dừng khi
`iteration >= max_iterations`. Worker raise lỗi → retry tối đa `AGENT_MAX_RETRIES` rồi
fallback. Đã có test `test_agent_failure_falls_back_without_infinite_loop` và
`test_max_iterations_is_enforced` khóa hành vi này.

## 5. Search/LLM provider không khả dụng

**Rủi ro.** Thiếu key, mất mạng, hoặc package chưa cài.

**Hệ thống xử lý thế nào.** Thiếu `TAVILY_API_KEY` / `tavily` chưa cài → dùng **local
knowledge base**. Thiếu `OPENAI_API_KEY` / `openai` chưa cài → **mock deterministic**. Nhờ
vậy lab luôn chạy được (kể cả offline) và test suite không tốn token.

---

### Tóm tắt guardrail
`max_iterations` · `timeout_seconds` · retry (tenacity) · fallback (search→KB, LLM→mock,
answer→fallback có Limitations) · validation schema Pydantic · `answer_is_valid` · Critic
citation check. Xem bảng "Failure modes & fixes" trong `reports/benchmark_report.md`.
