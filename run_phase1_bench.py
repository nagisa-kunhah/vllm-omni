from __future__ import annotations

import csv
import datetime
import gc
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path

import torch
import triton

import vllm_omni.diffusion.models.magi2.modeling as modeling_module
from vllm_omni.diffusion.models.magi2.configuration import Magi2Config, Magi2MoEConfig
from vllm_omni.diffusion.models.magi2.layers.cuda.moe_kernels import (
    routed_experts_bf16,
    routed_experts_fp8,
)
from vllm_omni.diffusion.models.magi2.modeling import (
    ForwardContext,
    Magi2MoELayer,
    Magi2MultiHeadMoE,
)
from vllm_omni.diffusion.models.magi2.attention_parallel import BaseParallel
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.models.magi2.weight_loading import load_fp8_bank

OUT_DIR = Path(__file__).resolve().parent
WORKTREE = Path("/home/nagisa/wt-magi2-quant-kernels")

WARMUP = 5
MEASURED = 20


def _git(args: list[str]) -> str:
    return subprocess.check_output(["git", "-C", str(WORKTREE), *args], text=True).strip()


def _collect_env() -> dict:
    diff_bytes = subprocess.check_output(["git", "-C", str(WORKTREE), "diff"])
    props = torch.cuda.get_device_properties(0)
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hostname": platform.node(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "triton": triton.__version__,
        "gpu_name": props.name,
        "gpu_sm": f"{props.major}.{props.minor}",
        "gpu_total_memory_bytes": props.total_memory,
        "worktree": str(WORKTREE),
        "git_branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "git_head": _git(["rev-parse", "HEAD"]),
        "git_dirty": bool(diff_bytes),
        "git_diff_sha256": hashlib.sha256(diff_bytes).hexdigest(),
        "warmup_iters": WARMUP,
        "measured_iters": MEASURED,
    }


def _fp64_exact(
    x: torch.Tensor,
    probs: torch.Tensor,
    ids: torch.Tensor,
    w_gate_up_f64: torch.Tensor,
    w_down_f64: torch.Tensor,
    num_experts: int,
    d_expert: int,
) -> torch.Tensor:
    local_heads = x.shape[1]
    top_k = probs.shape[-1]
    out = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    for head in range(local_heads):
        bank = slice(head * num_experts, (head + 1) * num_experts)
        gate_up = w_gate_up_f64[bank]
        down = w_down_f64[bank]
        inputs = x[:, head].double()
        for route in range(top_k):
            expert = ids[head, :, route]
            hidden = torch.einsum("sd,sfd->sf", inputs, gate_up[expert])
            gate = hidden[:, :d_expert].clamp(max=7.0)
            linear = hidden[:, d_expert:].clamp(-7.0, 7.0)
            hidden = gate * torch.sigmoid(1.702 * gate) * (linear + 1.0)
            out[:, head] += torch.einsum("sf,sdf->sd", hidden, down[expert]) * probs[head, :, route, None].double()
    return out


def _make_fp8_moe(
    num_heads: int,
    num_experts: int,
    d_head: int,
    d_expert: int,
    top_k: int,
    seed: int,
) -> Magi2MultiHeadMoE:
    config = Magi2MoEConfig(
        num_heads=num_heads,
        num_experts=num_experts,
        top_k=top_k,
        expert_intermediate_size=d_expert,
        online_fp8=True,
    )
    ep = Magi2ParallelGroup(None, 1, 0)
    moe = Magi2MultiHeadMoE(num_heads * d_head, config, ep_group=ep).cuda().eval()
    gen_cpu = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        moe.router.weight.copy_(torch.randn(moe.router.weight.shape, generator=gen_cpu) / (d_head**0.5))
        moe.router.expert_bias.copy_(torch.randn(moe.router.expert_bias.shape, generator=gen_cpu) * 0.1)
        w_gu = (
            torch.randn((num_heads * num_experts, 2 * d_expert, d_head), generator=gen_cpu) / (d_head**0.5)
        ).bfloat16()
        load_fp8_bank(moe.W_gate_up, moe.W_gate_up_scale, w_gu)
        del w_gu
        w_dn = (
            torch.randn((num_heads * num_experts, d_head, d_expert), generator=gen_cpu) / (d_expert**0.5)
        ).bfloat16()
        load_fp8_bank(moe.W_down, moe.W_down_scale, w_dn)
        del w_dn
    torch.cuda.empty_cache()
    return moe


def _make_bf16_weights(
    num_heads: int,
    num_experts: int,
    d_head: int,
    d_expert: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed + 1000)
    w_gu = (
        torch.randn((num_heads * num_experts, 2 * d_expert, d_head), generator=gen, device="cuda") / (d_head**0.5)
    ).bfloat16()
    w_dn = (
        torch.randn((num_heads * num_experts, d_head, d_expert), generator=gen, device="cuda") / (d_expert**0.5)
    ).bfloat16()
    return w_gu, w_dn


def _run_accuracy() -> list[dict]:
    rows: list[dict] = []
    cases = [
        ("H1_E64_D512_F2048_K8", 1, 64, 512, 2048, 8, 256),
        ("H2_E64_D512_F2048_K8", 2, 64, 512, 2048, 8, 256),
    ]
    for case_name, num_heads, num_experts, d_head, d_expert, top_k, tokens in cases:
        for seed in [0, 1, 2, 42]:
            moe = _make_fp8_moe(num_heads, num_experts, d_head, d_expert, top_k, seed)
            gen = torch.Generator(device="cuda").manual_seed(seed + 99)
            x = torch.randn((tokens, num_heads, d_head), generator=gen, device="cuda", dtype=torch.bfloat16)
            with torch.inference_mode():
                probs, ids = moe._route(x)
                w_gu_f64 = moe.W_gate_up.double() * moe.W_gate_up_scale[:, :, None].double()
                w_dn_f64 = moe.W_down.double() * moe.W_down_scale[:, :, None].double()
                exact = _fp64_exact(x, probs, ids, w_gu_f64, w_dn_f64, num_experts, d_expert)
                ref = moe._experts_reference(x, probs, ids)
                fused = routed_experts_fp8(
                    x, probs, ids, moe.W_gate_up, moe.W_down, moe.W_gate_up_scale, moe.W_down_scale
                )
                exact_norm = exact.norm().item()
                ref_diff = (ref.double() - exact).abs()
                fused_diff = (fused.double() - exact).abs()
                ref_rel = ((ref.double() - exact).norm() / exact_norm).item()
                fused_rel = ((fused.double() - exact).norm() / exact_norm).item()
                rows.append(
                    {
                        "case": case_name,
                        "seed": seed,
                        "tokens": tokens,
                        "num_heads": num_heads,
                        "num_experts": num_experts,
                        "d_head": d_head,
                        "d_expert": d_expert,
                        "top_k": top_k,
                        "ref_rel_l2_vs_fp64": round(ref_rel, 8),
                        "fused_rel_l2_vs_fp64": round(fused_rel, 8),
                        "ref_max_abs_vs_fp64": round(ref_diff.max().item(), 8),
                        "fused_max_abs_vs_fp64": round(fused_diff.max().item(), 8),
                        "fused_better_than_ref": fused_rel <= ref_rel,
                    }
                )
            del moe, x, probs, ids, w_gu_f64, w_dn_f64, exact, ref, fused
            gc.collect()
            torch.cuda.empty_cache()
    return rows


def _time_cuda(fn) -> tuple[list[float], int]:
    with torch.inference_mode():
        for _ in range(WARMUP):
            out = fn()
        del out
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times_ms: list[float] = []
        for _ in range(MEASURED):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            out = fn()
            end.record()
            torch.cuda.synchronize()
            times_ms.append(start.elapsed_time(end))
            del out
        peak_bytes = torch.cuda.max_memory_allocated()
    return times_ms, peak_bytes


def _summarize(times_ms: list[float]) -> dict:
    ordered = sorted(times_ms)
    return {
        "p50_ms": round(statistics.median(ordered), 4),
        "mean_ms": round(statistics.fmean(ordered), 4),
        "min_ms": round(ordered[0], 4),
        "p100_ms": round(ordered[-1], 4),
        "std_ms": round(statistics.stdev(ordered), 4) if len(ordered) > 1 else 0.0,
    }


def _run_microbench() -> tuple[list[dict], list[dict]]:
    raw_rows: list[dict] = []
    summary_rows: list[dict] = []
    configs = [
        ("H1_E256_D512_F2048_K8", 1, 256, 512, 2048, 8, [1, 16, 64, 256, 1024, 4096]),
        ("H2_E64_D512_F2048_K8", 2, 64, 512, 2048, 8, [64, 256, 1024, 4096]),
    ]
    for case_name, num_heads, num_experts, d_head, d_expert, top_k, token_list in configs:
        # First measure A (_experts_reference) and B (routed_experts_fp8) on identical FP8 weights + inputs/routes
        moe = _make_fp8_moe(num_heads, num_experts, d_head, d_expert, top_k, seed=42)
        fp8_weight_bytes = (
            moe.W_gate_up.nbytes + moe.W_down.nbytes + moe.W_gate_up_scale.nbytes + moe.W_down_scale.nbytes
        )
        route_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for tokens in token_list:
            gen = torch.Generator(device="cuda").manual_seed(100 + tokens)
            x = torch.randn((tokens, num_heads, d_head), generator=gen, device="cuda", dtype=torch.bfloat16)
            with torch.inference_mode():
                probs, ids = moe._route(x)
            route_cache[tokens] = (x.cpu(), probs.cpu(), ids.cpu())
            for variant, fn in [
                ("A_ref_fp8_dequant", lambda x=x, p=probs, i=ids: moe._experts_reference(x, p, i)),
                (
                    "B_triton_w8a16_fp8",
                    lambda x=x, p=probs, i=ids: routed_experts_fp8(
                        x, p, i, moe.W_gate_up, moe.W_down, moe.W_gate_up_scale, moe.W_down_scale
                    ),
                ),
            ]:
                times_ms, peak_bytes = _time_cuda(fn)
                for idx, t in enumerate(times_ms):
                    raw_rows.append(
                        {
                            "case": case_name,
                            "tokens": tokens,
                            "variant": variant,
                            "iter": idx,
                            "time_ms": round(t, 6),
                            "weight_bytes": fp8_weight_bytes,
                            "peak_allocated_bytes": peak_bytes,
                        }
                    )
                stats = _summarize(times_ms)
                summary_rows.append(
                    {
                        "case": case_name,
                        "tokens": tokens,
                        "variant": variant,
                        "weight_bytes": fp8_weight_bytes,
                        "peak_allocated_bytes": peak_bytes,
                        **stats,
                    }
                )
            del x, probs, ids
            torch.cuda.empty_cache()
        del moe
        gc.collect()
        torch.cuda.empty_cache()

        # Then measure C (routed_experts_bf16) on exact same inputs + routes
        w_gu_bf16, w_dn_bf16 = _make_bf16_weights(num_heads, num_experts, d_head, d_expert, seed=42)
        bf16_weight_bytes = w_gu_bf16.nbytes + w_dn_bf16.nbytes
        for tokens in token_list:
            x_cpu, probs_cpu, ids_cpu = route_cache[tokens]
            x = x_cpu.cuda()
            probs = probs_cpu.cuda()
            ids = ids_cpu.cuda()
            times_ms, peak_bytes = _time_cuda(
                lambda x=x, p=probs, i=ids: routed_experts_bf16(x, p, i, w_gu_bf16, w_dn_bf16)
            )
            for idx, t in enumerate(times_ms):
                raw_rows.append(
                    {
                        "case": case_name,
                        "tokens": tokens,
                        "variant": "C_triton_bf16",
                        "iter": idx,
                        "time_ms": round(t, 6),
                        "weight_bytes": bf16_weight_bytes,
                        "peak_allocated_bytes": peak_bytes,
                    }
                )
            stats = _summarize(times_ms)
            summary_rows.append(
                {
                    "case": case_name,
                    "tokens": tokens,
                    "variant": "C_triton_bf16",
                    "weight_bytes": bf16_weight_bytes,
                    "peak_allocated_bytes": peak_bytes,
                    **stats,
                }
            )
            del x, probs, ids
            torch.cuda.empty_cache()
        del w_gu_bf16, w_dn_bf16, route_cache
        gc.collect()
        torch.cuda.empty_cache()

    return raw_rows, summary_rows


def _run_layer_isolation() -> tuple[list[dict], list[dict]]:
    raw_rows: list[dict] = []
    summary_rows: list[dict] = []
    moe_cfg = Magi2MoEConfig(
        num_heads=1,
        num_experts=256,
        top_k=8,
        expert_intermediate_size=2048,
        shared_expert_intermediate_size=2048,
        modality_specific_expert_intermediate_size=2048,
        split_merge_intermediate_size=512,
        online_fp8=True,
    )
    cfg = Magi2Config(
        num_layers=4,
        hidden_size=2048,
        num_heads_q=16,
        num_heads_kv=8,
        intermediate_size=4096,
        moe=moe_cfg,
    )
    single = Magi2ParallelGroup(None, 1, 0)
    layout = BaseParallel(sp=single, ulysses=single, tp=single, outer=single, copy_engine=False)
    layer = Magi2MoELayer(cfg, layout=layout).cuda().eval()
    gen_cpu = torch.Generator().manual_seed(77)
    gen = torch.Generator(device="cuda").manual_seed(77)
    with torch.no_grad():
        for name, param in layer.named_parameters():
            if param.dtype == torch.float8_e4m3fn:
                continue
            param.copy_(torch.randn(param.shape, generator=gen, device="cuda") * 0.02)
        w_gu = (torch.randn(layer.moe_mlp.W_gate_up.shape, generator=gen_cpu) / (512**0.5)).bfloat16()
        load_fp8_bank(layer.moe_mlp.W_gate_up, layer.moe_mlp.W_gate_up_scale, w_gu)
        del w_gu
        w_dn = (torch.randn(layer.moe_mlp.W_down.shape, generator=gen_cpu) / (2048**0.5)).bfloat16()
        load_fp8_bank(layer.moe_mlp.W_down, layer.moe_mlp.W_down_scale, w_dn)
        del w_dn
    torch.cuda.empty_cache()

    orig_use = layer.moe_mlp._use_routed_kernels
    for tokens in [256, 1024]:
        v_tok = tokens // 2
        a_tok = tokens // 4
        t_tok = tokens - v_tok - a_tok
        modality = torch.cat(
            [
                torch.zeros(v_tok, dtype=torch.long, device="cuda"),
                torch.ones(a_tok, dtype=torch.long, device="cuda"),
                torch.full((t_tok,), 2, dtype=torch.long, device="cuda"),
            ]
        )
        ctx = ForwardContext(modality=modality, valid=tokens, split_sizes=[tokens])
        x = torch.randn((tokens, cfg.hidden_size), generator=gen, device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            x_norm = layer.pre_norm(x, ctx.sizes)
            x_split = layer.split_linear(x_norm)

        for mode, allow_kernel in [("baseline_ref_fp8", False), ("candidate_triton_fp8", True)]:
            if allow_kernel:
                layer.moe_mlp._use_routed_kernels = orig_use
            else:
                layer.moe_mlp._use_routed_kernels = lambda _x: False

            for scope, fn in [
                ("moe_mlp_only", lambda: layer.moe_mlp(x_split, ctx.split_sizes)),
                ("non_routed_ops", lambda: (
                    layer.shared_down_proj(modeling_module.swiglu7_cast(layer.shared_gate_up_proj(x_norm)))
                    + layer.modality_down_proj(
                        modeling_module.swiglu7_cast(layer.modality_gate_up_proj(x_norm, ctx.sizes)), ctx.sizes
                    )
                )),
                ("full_Magi2MoELayer", lambda: layer(x, ctx)),
            ]:
                times_ms, peak_bytes = _time_cuda(fn)
                for idx, t in enumerate(times_ms):
                    raw_rows.append(
                        {
                            "tokens": tokens,
                            "mode": mode,
                            "scope": scope,
                            "iter": idx,
                            "time_ms": round(t, 6),
                            "peak_allocated_bytes": peak_bytes,
                        }
                    )
                summary_rows.append(
                    {
                        "tokens": tokens,
                        "mode": mode,
                        "scope": scope,
                        "peak_allocated_bytes": peak_bytes,
                        **_summarize(times_ms),
                    }
                )
        del x, x_norm, x_split
        torch.cuda.empty_cache()

    layer.moe_mlp._use_routed_kernels = orig_use
    del layer
    gc.collect()
    torch.cuda.empty_cache()
    return raw_rows, summary_rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    modeling_module.execution_policy.set_deterministic(False) if hasattr(
        modeling_module.execution_policy, "set_deterministic"
    ) else None

    env = _collect_env()
    (OUT_DIR / "env.json").write_text(json.dumps(env, indent=2) + "\n")

    acc_rows = _run_accuracy()
    _write_csv(OUT_DIR / "accuracy.csv", acc_rows)
    (OUT_DIR / "accuracy.json").write_text(json.dumps(acc_rows, indent=2) + "\n")

    micro_raw, micro_summary = _run_microbench()
    _write_csv(OUT_DIR / "microbench_raw.csv", micro_raw)
    (OUT_DIR / "microbench_summary.json").write_text(json.dumps(micro_summary, indent=2) + "\n")

    layer_raw, layer_summary = _run_layer_isolation()
    _write_csv(OUT_DIR / "layer_bench_raw.csv", layer_raw)
    (OUT_DIR / "layer_bench_summary.json").write_text(json.dumps(layer_summary, indent=2) + "\n")

    print("DONE Phase 1 benchmark collection:")
    print(f"  accuracy rows: {len(acc_rows)}")
    print(f"  microbench summary rows: {len(micro_summary)}")
    print(f"  layer isolation summary rows: {len(layer_summary)}")


if __name__ == "__main__":
    main()
