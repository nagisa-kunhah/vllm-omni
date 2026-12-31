# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Small-batch BF16 routed-expert Triton kernels for MiniCPM-o 5.5 Thinker."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

DEFAULT_MAX_TOKENS = 2


if HAS_TRITON:

    @triton.jit
    def _small_batch_gate_up_kernel(
        x_ptr,
        w1_ptr,
        ids_ptr,
        temp_ptr,
        num_experts: tl.constexpr,
        top_k: tl.constexpr,
        hidden_size: tl.constexpr,
        inter_size: tl.constexpr,
        rows: tl.constexpr,
    ):
        route = tl.program_id(1)
        expert = tl.load(ids_ptr + route).to(tl.int64)
        valid = (expert >= 0) & (expert < num_experts)
        expert = tl.where(valid, expert, 0)
        j = tl.program_id(0) * rows + tl.arange(0, rows)
        k = tl.arange(0, hidden_size)
        x = tl.load(x_ptr + (route // top_k) * hidden_size + k).to(tl.float32)
        base = w1_ptr + expert * (2 * inter_size * hidden_size) + j[:, None] * hidden_size + k[None, :]
        up = tl.sum(tl.load(base).to(tl.float32) * x[None, :], 1)
        gate = tl.sum(tl.load(base + inter_size * hidden_size).to(tl.float32) * x[None, :], 1)
        tl.store(temp_ptr + route * inter_size + j, up * (gate * tl.sigmoid(gate)))

    @triton.jit
    def _small_batch_down_reduce_kernel(
        temp_ptr,
        w2_ptr,
        ids_ptr,
        scales_ptr,
        out_ptr,
        num_experts: tl.constexpr,
        hidden_size: tl.constexpr,
        inter_size: tl.constexpr,
        top_k: tl.constexpr,
        rows: tl.constexpr,
    ):
        j = tl.program_id(0) * rows + tl.arange(0, rows)
        k = tl.arange(0, inter_size)
        row = tl.program_id(1)
        acc = tl.full((rows,), 0.0, tl.float32)
        for r in tl.static_range(top_k):
            expert = tl.load(ids_ptr + row * top_k + r).to(tl.int64)
            valid = (expert >= 0) & (expert < num_experts)
            expert = tl.where(valid, expert, 0)
            x = tl.load(temp_ptr + (row * top_k + r) * inter_size + k).to(tl.float32)
            w = tl.load(w2_ptr + expert * (hidden_size * inter_size) + j[:, None] * inter_size + k[None, :])
            val = tl.sum(w.to(tl.float32) * x[None, :], 1)
            scale = tl.load(scales_ptr + row * top_k + r).to(tl.float32)
            acc += tl.where(valid, val.to(tl.bfloat16).to(tl.float32) * scale, 0.0)
        tl.store(out_ptr + row * hidden_size + j, acc)


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def is_small_batch_bf16_moe_eligible(
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    gate_rows: int = 2,
    down_rows: int = 2,
    tp_size: int = 1,
    ep_size: int = 1,
    expert_map: torch.Tensor | None = None,
    apply_router_weight_on_input: bool | None = False,
    activation_name: str = "silu",
) -> bool:
    """Return True when the zero-sort BF16 Triton fast path can execute this MoE call."""
    if not HAS_TRITON or max_tokens < 1 or tp_size != 1 or ep_size != 1:
        return False
    if expert_map is not None or apply_router_weight_on_input:
        return False
    if activation_name.lower() not in ("silu", "swiglu"):
        return False
    if hidden_states.ndim != 2 or output.shape != hidden_states.shape:
        return False
    num_tokens, hidden_size = hidden_states.shape
    if not (1 <= num_tokens <= max_tokens):
        return False
    if w1.ndim != 3 or w2.ndim != 3 or topk_ids.ndim != 2 or topk_weights.ndim != 2:
        return False
    num_experts, two_inter, w1_hidden = w1.shape
    w2_experts, w2_hidden, inter_size = w2.shape
    if (
        num_experts <= 0
        or w2_experts != num_experts
        or two_inter != 2 * inter_size
        or w1_hidden != hidden_size
        or w2_hidden != hidden_size
    ):
        return False
    if not (_is_power_of_two(hidden_size) and _is_power_of_two(inter_size)):
        return False
    if inter_size % gate_rows != 0 or hidden_size % down_rows != 0:
        return False
    if topk_ids.shape != topk_weights.shape or topk_ids.shape[0] != num_tokens or topk_ids.shape[1] < 1:
        return False
    if hidden_states.dtype != torch.bfloat16 or w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return False
    if output.dtype != torch.bfloat16 or topk_weights.dtype != torch.float32:
        return False
    if topk_ids.dtype not in (torch.int32, torch.int64):
        return False
    tensors = (output, hidden_states, w1, w2, topk_weights, topk_ids)
    return all(t.is_cuda and t.is_contiguous() for t in tensors)


def small_batch_bf16_routed_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    *,
    gate_rows: int = 2,
    down_rows: int = 2,
) -> torch.Tensor:
    """Compute BF16 SwiGLU routed experts directly for FlashInfer's ``[up, gate]`` layout."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for small_batch_bf16_routed_experts")
    num_tokens, hidden_size = hidden_states.shape
    num_experts, _, inter_size = w2.shape
    top_k = topk_ids.shape[1]
    ids_i32 = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    temp = hidden_states.new_empty((num_tokens * top_k, inter_size))
    _small_batch_gate_up_kernel[(inter_size // gate_rows, num_tokens * top_k)](
        hidden_states,
        w1,
        ids_i32,
        temp,
        num_experts,
        top_k,
        hidden_size,
        inter_size,
        gate_rows,
        num_warps=4,
    )
    _small_batch_down_reduce_kernel[(hidden_size // down_rows, num_tokens)](
        temp,
        w2,
        ids_i32,
        topk_weights,
        output,
        num_experts,
        hidden_size,
        inter_size,
        top_k,
        down_rows,
        num_warps=4,
    )
    return output


def _is_unquantized_tp1_flashinfer_experts(experts: Any) -> bool:
    if type(experts).__name__ != "FlashInferExperts":
        return False
    quant_config = getattr(experts, "quant_config", None)
    if quant_config is not None and getattr(quant_config, "weight_quant_dtype", None) is not None:
        return False
    if getattr(experts, "tp_size", 1) != 1 or getattr(experts, "ep_size", 1) != 1:
        return False
    if getattr(experts, "out_dtype", None) != torch.bfloat16:
        return False
    if getattr(experts, "use_deepseek_fp8_block_scale", False):
        return False
    for attr in ("gemm1_clamp_limit", "gemm1_alpha", "gemm1_beta", "w1_bias", "w2_bias"):
        if getattr(experts, attr, None) is not None:
            return False
    return True


def install_small_batch_bf16_moe(
    language_model: torch.nn.Module,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    gate_rows: int = 2,
    down_rows: int = 2,
) -> int:
    """Wrap eligible TP1/EP1 BF16 FlashInferExperts layers on ``language_model``."""
    if not HAS_TRITON or max_tokens < 1:
        logger.warning(
            "MiniCPM-o 5.5 small-batch BF16 MoE fast path wrapped 0 layers "
            "(has_triton=%s, max_tokens=%d); opt-in fast path is inactive.",
            HAS_TRITON,
            max_tokens,
        )
        return 0
    stats = getattr(language_model, "_small_batch_bf16_moe_stats", None)
    if not isinstance(stats, dict):
        stats = {"wrapped_layers": 0, "fast_path_calls": 0, "fallback_calls": 0}
        language_model._small_batch_bf16_moe_stats = stats
    wrapped = 0
    already_wrapped = 0
    for module in language_model.modules():
        quant_method = getattr(module, "quant_method", None)
        moe_kernel = getattr(quant_method, "moe_kernel", None)
        experts = getattr(moe_kernel, "fused_experts", None)
        if experts is None:
            continue
        if getattr(experts, "_omni_small_batch_bf16_moe_wrapped", False):
            already_wrapped += 1
            continue
        if not _is_unquantized_tp1_flashinfer_experts(experts):
            continue
        orig_apply: Callable[..., Any] = experts.apply

        def _make_wrapped(
            target_experts: Any,
            fallback_apply: Callable[..., Any],
        ) -> Callable[..., Any]:
            def _wrapped_apply(
                output: torch.Tensor,
                hidden_states: torch.Tensor,
                w1: torch.Tensor,
                w2: torch.Tensor,
                topk_weights: torch.Tensor,
                topk_ids: torch.Tensor,
                activation: Any,
                global_num_experts: int,
                expert_map: torch.Tensor | None,
                a1q_scale: torch.Tensor | None,
                a2_scale: torch.Tensor | None,
                workspace13: torch.Tensor | None,
                workspace2: torch.Tensor | None,
                expert_tokens_meta: Any,
                apply_router_weight_on_input: bool | None,
            ) -> Any:
                act_name = getattr(activation, "name", str(activation))
                if (
                    a1q_scale is None
                    and a2_scale is None
                    and is_small_batch_bf16_moe_eligible(
                        output,
                        hidden_states,
                        w1,
                        w2,
                        topk_weights,
                        topk_ids,
                        max_tokens=max_tokens,
                        gate_rows=gate_rows,
                        down_rows=down_rows,
                        tp_size=getattr(target_experts, "tp_size", 1),
                        ep_size=getattr(target_experts, "ep_size", 1),
                        expert_map=expert_map,
                        apply_router_weight_on_input=apply_router_weight_on_input,
                        activation_name=act_name,
                    )
                ):
                    stats["fast_path_calls"] += 1
                    small_batch_bf16_routed_experts(
                        hidden_states,
                        w1,
                        w2,
                        topk_ids,
                        topk_weights,
                        output,
                        gate_rows=gate_rows,
                        down_rows=down_rows,
                    )
                    return None
                stats["fallback_calls"] += 1
                return fallback_apply(
                    output,
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    activation,
                    global_num_experts,
                    expert_map,
                    a1q_scale,
                    a2_scale,
                    workspace13,
                    workspace2,
                    expert_tokens_meta,
                    apply_router_weight_on_input,
                )

            return _wrapped_apply

        experts.apply = _make_wrapped(experts, orig_apply)
        experts._omni_small_batch_bf16_moe_wrapped = True
        wrapped += 1
    stats["wrapped_layers"] = wrapped + already_wrapped
    if wrapped:
        logger.info(
            "Enabled MiniCPM-o 5.5 small-batch BF16 MoE fast path on %d layers (max_tokens=%d).",
            wrapped,
            max_tokens,
        )
    elif already_wrapped == 0:
        logger.warning(
            "MiniCPM-o 5.5 small-batch BF16 MoE fast path wrapped 0 layers (max_tokens=%d); "
            "opt-in fast path is inactive.",
            max_tokens,
        )
    return wrapped


__all__ = [
    "DEFAULT_MAX_TOKENS",
    "HAS_TRITON",
    "install_small_batch_bf16_moe",
    "is_small_batch_bf16_moe_eligible",
    "small_batch_bf16_routed_experts",
]
