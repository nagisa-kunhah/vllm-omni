# PR #11637 Follow-up Benchmark Report (RTX 6000D, Iris-5B)

- **Hardware / Env**: 1× NVIDIA RTX 6000D (84 GB), `vLLM-Omni` commit `4636e2d4b6c590b6089d2bb7bc06e3b12a7714c5`, `acvlab/ABot-World-0-5-5B-Iris`, BF16, 4 DMD steps, 16 FPS (`704×1280` E2E; plus `480×832` & `512×832` standalone).
- **Raw Data**:
  - `step1_standalone.json` (3-way standalone replay FPS/cache/VRAM, tensor-level PSNR/SSIM/Pearson, 480p/512p, CUDA multi-res `release()`)
  - `step2_e2e_summary.json` (same-server 3-way WebSocket E2E, `enable_diffusion_pipeline_profiler: true`, paired E2E PSNR/SSIM/Pearson, 15-session soak, default `wan` zero-regression)

---

## 1. Same-Server WebSocket E2E 3-Way A/B/C + Built-in Pipeline Profiler (`704×1280`, BF16, 4 steps)

All three backends ran on the exact same server config (`enable_diffusion_pipeline_profiler: true`, `gpu_memory_fraction: 0.15`, `enforce_eager: true`) across 3 identical scenes: `redwood_4b` (49f, seed 42, cold first request), `cars_3b` (37f, seed 7, warm), and `pan_3b` (37f, seed 99, warm).

| Backend | Cold First Media (`redwood_4b`) | Warm First Media (`cars`/`pan`) | Warm Steady Tick Median (12f) | Warm E2E FPS / Steady RTF (@16fps) | Profiler `_decode_realtime_chunk` (warm 12f median / share) | Whole-GPU Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`wan` (Full Wan 2.2)** | 24.586 s | 3.76–3.87 s | **3.318 s** (`redwood`: 3.400 s) | 3.52–3.56 FPS / 4.42× | **1.584 s** (47.7%) | 48,489 MiB (**47.35 GiB**) |
| **`fantasydecoder` (PR #11637)** | **4.607 s** (5.3× faster) | **3.49–3.55 s** | **2.250 s** (`redwood`: 2.353 s) | **4.59–4.63 FPS (+30.1%)** / **3.00×** | **0.525 s** (**3.02× faster**, 23.3%) | 38,993 MiB (**38.08 GiB**, **-9.27 GiB**) |
| **`taew2_2`** | 3.933 s | 2.85–2.86 s | 1.709 s (`redwood`: 1.799 s) | 5.89–5.90 FPS / 2.28× | 0.012 s (0.7%) | 35,619 MiB (**34.78 GiB**) |

---

## 2. Multi-Scene Paired Quality vs. Full Wan (`PSNR / SSIM / Pearson`)

### 2.1 Standalone Replay on Identical Captured Iris Latents (Tensor-Level, No H.264 Loss, `704×1280`)

| Clip | Comparison | PSNR Mean / Med / Min (dB) | SSIM Mean / Med / Min | Pearson Mean / Min | Temporal Delta Diff (Mean / Max) |
| --- | --- | ---: | ---: | ---: | ---: |
| **25f (`z25.pt`)** | `fantasydecoder` vs `wan` | **29.72 / 29.59 / 28.25** | **0.8640 / 0.8486 / 0.7922** | **0.9804 / 0.9726** | 0.0111 / 0.0171 |
| **25f (`z25.pt`)** | `taew2_2` vs `wan` | 24.92 / 24.78 / 23.19 | 0.6579 / 0.6294 / 0.5351 | 0.9399 / 0.9135 | 0.0088 / 0.0236 |
| **97f (`z97.pt`)** | `fantasydecoder` vs `wan` | **29.61 / 29.41 / 26.79** | **0.8471 / 0.8360 / 0.7615** | **0.9774 / 0.9590** | 0.0115 / 0.0182 |
| **97f (`z97.pt`)** | `taew2_2` vs `wan` | 25.42 / 24.90 / 23.19 | 0.6685 / 0.6418 / 0.5351 | 0.9395 / 0.9106 | 0.0105 / 0.0258 |

### 2.2 WebSocket E2E Paired MP4 Quality Across 3 Scenes (vs. `wan`)

| Scene | Comparison | PSNR Mean / Med / Min (dB) | SSIM Mean / Med / Min | Pearson Mean / Min |
| --- | --- | ---: | ---: | ---: |
| **`redwood_4b` (49f, seed 42)** | `fantasydecoder` vs `wan` | **28.86 / 28.69 / 27.70** | **0.8249 / 0.8131 / 0.7645** | **0.9767 / 0.9698** |
| **`redwood_4b` (49f, seed 42)** | `taew2_2` vs `wan` | 24.63 / 24.24 / 22.92 | 0.6362 / 0.5995 / 0.5234 | 0.9366 / 0.9113 |
| **`cars_3b` (37f, seed 7)** | `fantasydecoder` vs `wan` | **36.26 / 36.78 / 33.09** | **0.9684 / 0.9721 / 0.9554** | **0.9985 / 0.9971** |
| **`cars_3b` (37f, seed 7)** | `taew2_2` vs `wan` | 32.57 / 32.69 / 30.93 | 0.9522 / 0.9522 / 0.9419 | 0.9966 / 0.9954 |
| **`pan_3b` (37f, seed 99)** | `fantasydecoder` vs `wan` | **28.88 / 28.80 / 27.36** | **0.8326 / 0.8209 / 0.7753** | **0.9773 / 0.9682** |
| **`pan_3b` (37f, seed 99)** | `taew2_2` vs `wan` | 24.52 / 24.20 / 22.65 | 0.6422 / 0.6102 / 0.5178 | 0.9367 / 0.9082 |

---

## 3. Default `wan` Path Zero-Regression Verification

Comparing a server config with `abot_vae` **omitted** (default) vs. explicit `abot_vae: wan` on the exact same 2-block (25f, seed 2026) request:
- **MP4 SHA-256**: `0bd0d3a3c2210449f0b79c346597062e49c168b7fa4c58e902c9cd0daf838ca6` (**byte-for-byte identical**).
- **Decoded Frames (25/25)**: `exact_pixel_match = True`, `PSNR = inf`, `SSIM = 1.0`, `Pearson = 1.0`, `max_abs = 0`.

---

## 4. 15-Session Continuous Soak Test (`fantasydecoder`, 25f/session)

- **Completion**: **15 / 15 passed** (all PyAV-verified 25f `1280×704`, non-zero luma range).
- **Latency stability**: `min = 5.659 s`, `median = 5.775 s`, `max = 6.110 s` (first 5 mean `5.885 s` → last 5 mean `5.734 s`, zero upward trend).
- **Memory stability**: Post-session whole-GPU VRAM stayed locked at **`38,993 MiB`** across all 15 runs (`vram_drift = 0.0 MiB`).

---

## 5. Multi-Resolution Standalone Benchmark (`480p` / `512p` / `704p`) & CUDA `release()`

| Resolution (97f / 25 latents) | Wan 2.2 FPS / Cache | FantasyDecoder FPS / Cache | Speedup / Cache Ratio | TAEW2.2 FPS / Cache |
| --- | ---: | ---: | ---: | ---: |
| **`480×832` (30×52)** | 14.28 FPS / 1.33 GiB | **82.78 FPS** / **33.3 MiB** | **5.80×** / **40.8× smaller** | 1,823.25 FPS / 16.0 MiB |
| **`512×832` (32×52)** | 13.37 FPS / 1.42 GiB | **76.39 FPS** / **35.5 MiB** | **5.71×** / **40.8× smaller** | 1,756.22 FPS / 17.1 MiB |
| **`704×1280` (44×80)** | 6.16 FPS / 3.00 GiB | **23.40 FPS** / **75.2 MiB** | **3.80×** / **40.8× smaller** | 1,100.39 FPS / 36.1 MiB |

- **CUDA multi-resolution switch + `release()`**: Tested `480×832 → 512×832 → 704×1280 → 480×832` sequentially on GPU; every step matched `persistent_state_bytes() == state.nbytes()` exactly, raised `ValueError` on mid-stream resolution change, and returned cleanly to the exact prior allocator footprint on returning to `480×832`.
- **Note on VBench/WBench**: Not installed in the benchmark venv (`ModuleNotFoundError: vbench`), and `/autodl-fs/data/vllm_omni_bench_venv` sits on a slow/nearly-full FUSE mount, so VBench/WBench was not run (consistent with comparable decoder PRs #10474/#10106/#11432).
