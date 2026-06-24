"""Render a JSONL run trace into a human-readable Markdown 'trace evidence' file.

Usage:
    python scripts/render_trace.py reports/traces/trace_<id>.jsonl > reports/traces/SAMPLE_TRACE.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def render(path: Path) -> str:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    header = next((r for r in rows if r.get("event") == "run_start"), {})
    footer = next((r for r in rows if r.get("event") == "run_end"), {})
    steps = [r for r in rows if "step" in r]

    tot_in = sum(s.get("input_tokens") or 0 for s in steps)
    tot_out = sum(s.get("output_tokens") or 0 for s in steps)
    tot_cost = sum(s.get("cost_usd") or 0 for s in steps)
    tot_lat = sum(s.get("latency_ms") or 0 for s in steps)

    out: list[str] = []
    out.append("# Trace Evidence — Multi-Agent Run\n")
    out.append(
        "> Generated từ trace JSONL local (`reports/traces/`). Mỗi call LLM cũng được đẩy "
        "lên **LangSmith** project `multi-agent-research-lab` (xem link cuối file).\n"
    )
    out.append("## Run summary\n")
    out.append("| Field | Value |")
    out.append("|---|---|")
    out.append(f"| run_id | `{header.get('run_id')}` |")
    out.append(f"| query | {header.get('query')} |")
    out.append(f"| status | **{footer.get('status')}** |")
    out.append(f"| total steps | {len(steps)} |")
    out.append(f"| total tokens | {tot_in + tot_out} (in {tot_in} / out {tot_out}) |")
    out.append(f"| estimated cost | ${tot_cost:.6f} |")
    out.append(f"| sum agent latency | {tot_lat:.0f} ms |")
    out.append("")

    out.append("## Step-by-step\n")
    out.append("| Step | Agent | Event | Route | Latency (ms) | Tokens (in/out) | Cost ($) | In → Out summary |")
    out.append("|---:|---|---|---|---:|---:|---:|---|")
    for s in steps:
        tok = ""
        if s.get("input_tokens") or s.get("output_tokens"):
            tok = f"{s.get('input_tokens') or 0}/{s.get('output_tokens') or 0}"
        cost = "" if not s.get("cost_usd") else f"{s['cost_usd']:.6f}"
        in_sum = (s.get("input_summary") or "").replace("|", "\\|")[:45]
        out_sum = (s.get("output_summary") or s.get("error") or "").replace("|", "\\|")[:55]
        summary = f"{in_sum} → {out_sum}" if in_sum else out_sum
        out.append(
            f"| {s['step']} | {s['agent']} | {s['event']} | {s.get('route_decision') or ''} "
            f"| {s.get('latency_ms')} | {tok} | {cost} | {summary} |"
        )
    out.append("")

    out.append("## Raw JSONL (first lines)\n")
    out.append("```json")
    for r in rows[: min(len(rows), 11)]:
        out.append(json.dumps(r, ensure_ascii=False))
    out.append("```")
    out.append("")
    out.append("## LangSmith\n")
    out.append(
        "- Project: **multi-agent-research-lab** — https://smith.langchain.com/ "
        "(lọc theo project name; mỗi chat completion là 1 span có model/tokens/latency).\n"
        "- Local trace file: `reports/traces/`.\n"
    )
    return "\n".join(out)


if __name__ == "__main__":
    src = Path(sys.argv[1])
    sys.stdout.write(render(src))
