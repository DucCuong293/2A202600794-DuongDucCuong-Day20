# Multi-Agent Research System — Benchmark Report

_LLM provider for this run: **openai**. With `mock` the numbers are deterministic; set `OPENAI_API_KEY` for real-model runs._

## 1. Lab objective
Build a multi-agent research system that takes a long research question, retrieves and references information, analyses it, and writes a final cited answer — then compare a **single-agent baseline** against a **supervisor-coordinated multi-agent workflow** (Researcher → Analyst → Writer) on concrete metrics.

## 2. Single-agent architecture
One generalist agent does research + analysis + writing in a single LLM pass over the retrieved sources. Simple and cheap, but no separation of concerns and no internal validation loop.

```text
Query -> [search] -> Single Agent (research+analyse+write) -> Answer
```

## 3. Multi-agent architecture
A deterministic Supervisor routes the shared state through specialised workers and enforces guardrails (max iterations, timeout, retry, validation, fallback).

```text
Query
  -> Supervisor (router)
       |-- Researcher -> sources + research_notes
       |-- Analyst    -> analysis_notes (findings, comparison, risks, outline)
       |-- Writer     -> final_answer (+ citations, self-check)
       |-- (Critic)   -> citation-coverage review
  -> validate -> done | retry writer | fallback
```

## 4. Metric comparison (aggregate)

| Run | Latency (s) | Cost (USD) | Quality | Citation Cov. | Tokens | Failure Rate | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| single-agent | 4.178 | 0.001154 | 9.4 | 0.70 | 3157 | 0.00 | avg over 5 queries |
| multi-agent | 9.158 | 0.003727 | 9.4 | 0.72 | 11800 | 0.00 | avg over 5 queries |

### Head-to-head
- **Quality**: multi-agent 9.4 vs single 9.4 (Δ +0.0)
- **Latency**: multi-agent 9.158s vs single 4.178s (Δ +4.980s)
- **Cost**: multi-agent $0.003727 vs single $0.001154 (Δ $+0.002573)


### Per-query detail

| Architecture | Query | Latency (s) | Quality | Citation Cov. | Tokens | Status |
|---|---|---:|---:|---:|---:|---|
| single-agent | Research GraphRAG state-of-the-art and write … | 8.870 | 9.0 | 0.50 | 292 | success |
| single-agent | Compare LangGraph and traditional agent orche… | 3.005 | 9.5 | 0.75 | 713 | success |
| single-agent | Explain when multi-agent systems outperform s… | 3.005 | 9.5 | 0.75 | 710 | success |
| single-agent | Analyze the risks of using autonomous agents … | 3.005 | 9.5 | 0.75 | 705 | success |
| single-agent | Summarize best practices for tracing and eval… | 3.006 | 9.5 | 0.75 | 737 | success |
| multi-agent | Research GraphRAG state-of-the-art and write … | 9.710 | 9.2 | 0.60 | 1486 | success |
| multi-agent | Compare LangGraph and traditional agent orche… | 9.019 | 9.5 | 0.75 | 2582 | success |
| multi-agent | Explain when multi-agent systems outperform s… | 9.023 | 9.5 | 0.75 | 2480 | success |
| multi-agent | Analyze the risks of using autonomous agents … | 9.020 | 9.5 | 0.75 | 2586 | success |
| multi-agent | Summarize best practices for tracing and eval… | 9.018 | 9.5 | 0.75 | 2666 | success |

## 5. Example trace (multi-agent, first query)

| Step | Agent | Event | Route | Latency (ms) | Output summary |
|---:|---|---|---|---:|---|
| 1 | supervisor | route | researcher | 0.0 | no research notes yet |
| 2 | researcher | research |  | 3230.1 | 2 sources, confidence=0.433 |
| 3 | supervisor | route | analyst | 0.0 | research done, analysis missing |
| 4 | analyst | analyze |  | 3230.67 | 2 findings, 2 risks |
| 5 | supervisor | route | writer | 0.0 | analysis done, answer missing |
| 6 | writer | write |  | 3244.22 | 215 words, 2 citations, checks={'answers_query': True, 'uses |
| 7 | supervisor | route | done | 0.0 | answer passed validation |
| 8 | critic | review |  | 0.0 | coverage=0.6, warnings=[] |
| 9 | workflow | complete |  | 9709.31 | status=success, route_history=['researcher', 'analyst', 'wri |

## 6. When multi-agent is better
- Long, multi-part research questions where a dedicated Researcher improves recall and a separate Writer improves structure.
- Tasks that benefit from an explicit validation/critic loop and citation grounding.
- Workloads where traceability and per-role debugging matter.

## 7. When NOT to use multi-agent
- Short factual lookups: the extra Supervisor/Analyst hops add latency and token cost for little quality gain.
- Tight latency or cost budgets.
- Tasks that are not decomposable into distinct roles.

## 8. Failure modes & fixes
| Failure mode | Symptom | Guardrail / fix |
|---|---|---|
| Infinite loop | agent never completes | `max_iterations` + `timeout_seconds` stop condition |
| Weak/short answer | fails validation | supervisor retries Writer up to `agent_max_retries`, then accepts with limitations |
| LLM/provider failure | exception or empty output | retry, then deterministic mock fallback |
| Search returns nothing | no sources | local knowledge-base fallback always returns top-k |
| Hallucinated citation | `[n]` with no source | Critic flags invalid indices; Writer only cites retrieved sources |
| Lost context on hand-off | agents disagree | single shared `ResearchState` is the source of truth |

## 9. How to improve further
- Add an LLM-as-judge for quality scoring alongside the deterministic rubric.
- Parallelise Researcher sub-queries.
- Add semantic retrieval (embeddings) to the local KB.
- Stream traces to LangSmith/Langfuse for richer dashboards.

