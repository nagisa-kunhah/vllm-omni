"""Analyze P02 latency, CUDA graph memory, and capture deltas from raw traces."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

BASE = Path("/workspace/p02")
out: dict = {}

for mode in ["baseline_256", "p02_1024", "eager_ref"]:
    s = json.loads((BASE / mode / "summary.json").read_text())
    tr = s["t_ready"]
    evs = [json.loads(l) for l in (BASE / mode / "thinker_trace.jsonl").read_text().splitlines() if l.strip()]
    post = [e for e in evs if e["ts"] >= tr]
    by_key: dict[str, list[float]] = {}
    caps = []
    for e in post:
        k = f"{e['tokens']}:{e['outcome']}"
        by_key.setdefault(k, []).append(e["dur_ms"])
        if e["outcome"] == "capture":
            caps.append(
                {
                    k2: e[k2]
                    for k2 in (
                        "tokens",
                        "dur_ms",
                        "alloc_before_mb",
                        "alloc_after_mb",
                        "alloc_delta_mb",
                        "res_before_mb",
                        "res_after_mb",
                        "res_delta_mb",
                        "cached_graphs",
                    )
                }
            )
    stats = {}
    for k, vals in sorted(by_key.items()):
        sv = sorted(vals)
        stats[k] = {
            "n": len(sv),
            "med": round(statistics.median(sv), 2),
            "mean": round(statistics.mean(sv), 2),
            "min": round(sv[0], 2),
            "max": round(sv[-1], 2),
        }
    ref_u0 = [x["unit_latencies_ms"][0] for x in s["ref_sessions"][3:]]
    ref_u12 = [v for x in s["ref_sessions"][3:] for v in x["unit_latencies_ms"][1:]]
    tool_u0 = [x["unit_latencies_ms"][0] for x in s["tool_sessions"][3:]]
    tool_u12 = [v for x in s["tool_sessions"][3:] for v in x["unit_latencies_ms"][1:]]
    out[mode] = {
        "thinker_ms": stats,
        "captures": caps,
        "e2e_ref_u0_med": round(statistics.median(ref_u0), 2) if ref_u0 else None,
        "e2e_ref_u12_med": round(statistics.median(ref_u12), 2) if ref_u12 else None,
        "e2e_tool_u0_med": round(statistics.median(tool_u0), 2) if tool_u0 else None,
        "e2e_tool_u12_med": round(statistics.median(tool_u12), 2) if tool_u12 else None,
        "final_alloc_mb": post[-1]["alloc_after_mb"] if post else None,
        "final_res_mb": post[-1]["res_after_mb"] if post else None,
    }

(BASE / "p02_latency_memory_report.json").write_text(json.dumps(out, indent=2))
for m in ["baseline_256", "p02_1024", "eager_ref"]:
    print(f"== {m} alloc={out[m]['final_alloc_mb']} res={out[m]['final_res_mb']} e2e278={out[m]['e2e_ref_u0_med']} e2e793={out[m]['e2e_tool_u0_med']}")
    for k, v in out[m]["thinker_ms"].items():
        if k.split(":")[1] in ("replay", "fallback:query_len_too_long", "eager_disabled"):
            print(f"  {k}: n={v['n']} med={v['med']} mean={v['mean']} [{v['min']}-{v['max']}]")
print("== CAPTURES p02_1024 ==")
for c in out["p02_1024"]["captures"]:
    print(f"  tok={c['tokens']} d_alloc={c['alloc_delta_mb']}MB d_res={c['res_delta_mb']}MB res={c['res_before_mb']}->{c['res_after_mb']}MB")
