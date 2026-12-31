# Issue #13382 — MiniCPM-o 5.5 Short-Prefill CUDA Graph Diagnostics (P01) & Acceleration (P02) Raw Evidence

- **Hardware:** 1× NVIDIA RTX PRO 6000 Max-Q Workstation Edition (96 GB, SM120)
- **Software:** `vllm 0.36.0`, `torch 2.14.0+cu132`, base `vllm-omni` `43cab3efac`
- **Model:** `openbmb/MiniCPM-o-5_5` (Stage 0 BF16 Thinker, official `minicpmo_5_5.yaml` Stage 0 settings)

## Contents
- `p01/run_real_misses/` — Live duplex miss diagnostics (`summary.json`, `prefill_stats_live.json`, `prefill_events.jsonl`), plus `p01/run_adm1/` and `p01/run_adm2/` (`max_prefill_admissions=1` vs `2`) and reproducer scripts (`run_p01_real_misses.py`, `run_p01_full.py`, YAML configs).
- `p02/` — Baseline (`baseline_256/`), accelerated (`p02_1024/`), and pure eager reference (`eager_ref/`) raw traces, latency/memory summary (`p02_latency_memory_report.json`), two-append layer-by-layer Canvas/KV/GDN state parity report (`p02_parity_report.json`), and benchmark/analysis scripts.
