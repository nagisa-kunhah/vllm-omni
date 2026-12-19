### End-to-end HTTP serving

The two posters were served on the same three RTX PRO 6000 Blackwell Server Edition GPUs. Stage 0 used GPU 0. Stage 1 used GPUs 1 and 2 with Ulysses degree 2. Each configuration served one warmup and three timed serial requests per poster at 1024 × 1024, six layers, 12 steps, guidance 2.0 and seed 42. All requests returned seven RGBA PNGs. The Full baseline uses one VAE rank. Height and width use two. The main baseline is `b238947f` and the PR candidate is `b9b5a035`. Both used model revision `9fabca8b62a67f1f53a957d46389c00451c11e52`, bf16, vLLM 0.35.0 and the same stage profiler.

HTTP measures time through receipt of the complete response. Peak device memory is the largest per-GPU NVML reading across all three timed requests, sampled every 50 ms including resident weights and caches. Stage and VAE times are medians. Speedup is relative to Full on the candidate for the same poster.

| Poster | Revision / VAE | HTTP P50 / P100 (s) | HTTP speedup | Stage 0 / Stage 1 (s) | VAE decode (s) | Peak device (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Card | main base / Full | 22.18 / 22.23 | 1.00× | 0.20 / 20.64 | 0.499 | 54.89 |
| Card | Candidate / Full | 22.27 / 22.28 | 1.00× | 0.22 / 20.68 | 0.499 | 54.89 |
| Card | Candidate / Single-rank tiled | 22.85 / 22.89 | 0.97× | 0.19 / 21.21 | 0.873 | 52.62 |
| Card | Candidate / Tile parallel | 22.43 / 22.47 | 0.99× | 0.20 / 20.83 | 0.495 | 52.62 |
| Card | Candidate / Height | 22.16 / 22.16 | 1.01× | 0.19 / 20.61 | 0.407 | 52.62 |
| Card | Candidate / Width | 22.18 / 22.18 | 1.00× | 0.20 / 20.61 | 0.424 | 52.62 |
| Botanical | main base / Full | 22.04 / 22.06 | 1.00× | 0.13 / 21.06 | 0.500 | 54.89 |
| Botanical | Candidate / Full | 22.14 / 22.22 | 1.00× | 0.16 / 21.12 | 0.499 | 54.89 |
| Botanical | Candidate / Single-rank tiled | 22.73 / 22.74 | 0.97× | 0.12 / 21.61 | 0.871 | 52.63 |
| Botanical | Candidate / Tile parallel | 22.33 / 22.38 | 0.99× | 0.13 / 21.25 | 0.497 | 52.63 |
| Botanical | Candidate / Height | 22.06 / 22.08 | 1.00× | 0.14 / 21.00 | 0.406 | 52.63 |
| Botanical | Candidate / Width | 21.98 / 22.04 | 1.01× | 0.11 / 20.99 | 0.425 | 52.63 |

Both commits used eager execution for both stages. On the pinned main baseline the compiled diffusion warmup failed in the Ulysses path under torch 2.14.0+cu130. The serving comparison therefore measures the eager configuration. Each poster and configuration has three timed samples.

Across the seven RGBA outputs per timed request, the maximum alpha difference from candidate Full was 3/255 for Height and 2/255 for Width. The lowest RGBA PSNR across the two posters was 61.35 dB for Height and 66.89 dB for Width. On Card, both tiled modes reached an alpha difference of 255/255. Main Full and candidate Full produced identical RGBA pixels on both posters.

In the separate seven-output fixed-latent replay, Height sped up VAE decode by 1.87× on two ranks and 3.39× on four. Width reached 1.80× and 3.14×. The replay summary includes the single-output measurements and per-rank peak allocated memory. Two checkpoint tests and three NCCL fault-injection tests passed. The Ray test confirmed both worker processes exited, the pending waiter received an error, and a later RPC was rejected.

After local verification, Vast accepted the stop request for instance 66637327 at 13:58 Shanghai time on December 19. The recorded response is in stop-confirm.log.
