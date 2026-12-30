# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for MiniCPM-o 5.5 small-batch BF16 MoE kernels."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_omni.model_executor.models.minicpmo_5_5.moe_kernels import (
    HAS_TRITON,
    install_small_batch_bf16_moe,
    is_small_batch_bf16_moe_eligible,
    small_batch_bf16_routed_experts,
)

CUDA_TRITON = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="CUDA and Triton are required",
)


def _reference_bf16_routed_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    num_tokens, hidden_size = hidden_states.shape
    num_experts = w1.shape[0]
    out = torch.zeros((num_tokens, hidden_size), device=hidden_states.device, dtype=torch.float32)
    for row in range(num_tokens):
        x = hidden_states[row].float()
        for r in range(topk_ids.shape[1]):
            expert = int(topk_ids[row, r].item())
            if not (0 <= expert < num_experts):
                continue
            up, gate = (w1[expert].float() @ x).chunk(2, dim=0)
            mid = (up * torch.nn.functional.silu(gate)).to(torch.bfloat16).float()
            down = (w2[expert].float() @ mid).to(torch.bfloat16).float()
            out[row] += down * topk_weights[row, r].float()
    return out.to(torch.bfloat16)


@CUDA_TRITON
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize(
    ("num_experts", "hidden_size", "inter_size", "top_k"),
    [
        (12, 64, 16, 2),
        (16, 128, 32, 8),
        (32, 2048, 512, 8),
    ],
)
def test_small_batch_bf16_routed_experts_parity(
    batch_size: int,
    num_experts: int,
    hidden_size: int,
    inter_size: int,
    top_k: int,
) -> None:
    torch.manual_seed(19 + batch_size + hidden_size)
    device = torch.device("cuda")
    hidden_states = torch.randn((batch_size, hidden_size), device=device, dtype=torch.bfloat16) * 0.1
    w1 = torch.randn((num_experts, 2 * inter_size, hidden_size), device=device, dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden_size, inter_size), device=device, dtype=torch.bfloat16) * 0.05
    ids = torch.stack([torch.randperm(num_experts, device=device)[:top_k] for _ in range(batch_size)]).to(torch.int32)
    weights = torch.randn((batch_size, top_k), device=device, dtype=torch.float32).softmax(dim=-1)
    output = torch.empty_like(hidden_states)

    small_batch_bf16_routed_experts(hidden_states, w1, w2, ids, weights, output)
    expected = _reference_bf16_routed_experts(hidden_states, w1, w2, ids, weights)
    torch.testing.assert_close(output, expected, atol=2e-3, rtol=2e-2)


@CUDA_TRITON
@pytest.mark.parametrize("bad_expert_id", [-1, 16, 2**31 - 1])
def test_small_batch_bf16_routed_experts_masks_invalid_ids(bad_expert_id: int) -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    num_experts, hidden_size, inter_size, top_k = 16, 128, 32, 8
    hidden_states = torch.randn((2, hidden_size), device=device, dtype=torch.bfloat16) * 0.1
    w1 = torch.randn((num_experts, 2 * inter_size, hidden_size), device=device, dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((num_experts, hidden_size, inter_size), device=device, dtype=torch.bfloat16) * 0.05
    ids = torch.stack([torch.randperm(num_experts, device=device)[:top_k] for _ in range(2)]).to(torch.int32)
    ids[0, 0] = bad_expert_id
    ids[1, 3] = bad_expert_id
    weights = torch.randn((2, top_k), device=device, dtype=torch.float32).softmax(dim=-1)
    output = torch.empty_like(hidden_states)

    small_batch_bf16_routed_experts(hidden_states, w1, w2, ids, weights, output)
    expected = _reference_bf16_routed_experts(hidden_states, w1, w2, ids, weights)
    torch.testing.assert_close(output, expected, atol=2e-3, rtol=2e-2)


@CUDA_TRITON
def test_small_batch_eligibility_rejects_large_batch_and_unsupported_configs() -> None:
    device = torch.device("cuda")
    w1 = torch.empty((16, 64, 128), device=device, dtype=torch.bfloat16)
    w2 = torch.empty((16, 128, 32), device=device, dtype=torch.bfloat16)
    x_ok = torch.empty((2, 128), device=device, dtype=torch.bfloat16)
    out_ok = torch.empty_like(x_ok)
    ids_ok = torch.zeros((2, 8), device=device, dtype=torch.int32)
    w_ok = torch.ones((2, 8), device=device, dtype=torch.float32)

    assert is_small_batch_bf16_moe_eligible(out_ok, x_ok, w1, w2, w_ok, ids_ok, max_tokens=2)

    for bad_batch in (3, 4, 8, 16):
        xb = torch.empty((bad_batch, 128), device=device, dtype=torch.bfloat16)
        assert not is_small_batch_bf16_moe_eligible(
            torch.empty_like(xb),
            xb,
            w1,
            w2,
            torch.ones((bad_batch, 8), device=device, dtype=torch.float32),
            torch.zeros((bad_batch, 8), device=device, dtype=torch.int32),
            max_tokens=2,
        )

    assert not is_small_batch_bf16_moe_eligible(out_ok, x_ok, w1, w2, w_ok, ids_ok, tp_size=2)
    assert not is_small_batch_bf16_moe_eligible(out_ok, x_ok, w1, w2, w_ok, ids_ok, ep_size=2)
    assert not is_small_batch_bf16_moe_eligible(out_ok, x_ok, w1, w2, w_ok, ids_ok, apply_router_weight_on_input=True)
    assert not is_small_batch_bf16_moe_eligible(
        out_ok, x_ok, w1, w2, w_ok, ids_ok, expert_map=torch.arange(16, device=device, dtype=torch.int32)
    )
    assert not is_small_batch_bf16_moe_eligible(out_ok, x_ok, w1, w2, w_ok, ids_ok, activation_name="gelu")
    assert not is_small_batch_bf16_moe_eligible(out_ok, x_ok.float(), w1, w2, w_ok, ids_ok)


@CUDA_TRITON
def test_install_small_batch_bf16_moe_dispatches_and_falls_back() -> None:
    fallback_calls: list[int] = []

    class FlashInferExperts:
        def __init__(self, *, weight_quant_dtype=None, tp_size=1):
            self.quant_config = SimpleNamespace(weight_quant_dtype=weight_quant_dtype)
            self.tp_size = tp_size
            self.ep_size = 1
            self.out_dtype = torch.bfloat16
            self.use_deepseek_fp8_block_scale = False
            self.gemm1_clamp_limit = None
            self.gemm1_alpha = None
            self.gemm1_beta = None

        def apply(self, output, hidden_states, *args):
            fallback_calls.append(hidden_states.shape[0])
            output.fill_(7.0)

    class _FakeMoELayer(nn.Module):
        def __init__(self, experts):
            super().__init__()
            self.quant_method = SimpleNamespace(moe_kernel=SimpleNamespace(experts=experts))

    eligible_experts = FlashInferExperts()
    quantized_experts = FlashInferExperts(weight_quant_dtype=torch.float8_e4m3fn)
    tp2_experts = FlashInferExperts(tp_size=2)
    model = nn.Sequential(
        _FakeMoELayer(eligible_experts),
        _FakeMoELayer(quantized_experts),
        _FakeMoELayer(tp2_experts),
    )

    assert install_small_batch_bf16_moe(model, max_tokens=2) == 1
    assert install_small_batch_bf16_moe(model, max_tokens=2) == 0

    device = torch.device("cuda")
    w1 = torch.randn((16, 64, 128), device=device, dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((16, 128, 32), device=device, dtype=torch.bfloat16) * 0.05
    act = SimpleNamespace(name="SILU")

    x2 = torch.randn((2, 128), device=device, dtype=torch.bfloat16) * 0.1
    out2 = torch.empty_like(x2)
    ids2 = torch.stack([torch.randperm(16, device=device)[:8] for _ in range(2)]).to(torch.int32)
    w2_scales = torch.randn((2, 8), device=device, dtype=torch.float32).softmax(dim=-1)
    eligible_experts.apply(out2, x2, w1, w2, w2_scales, ids2, act, 16, None, None, None, None, None, None, False)
    assert fallback_calls == []
    torch.testing.assert_close(out2, _reference_bf16_routed_experts(x2, w1, w2, ids2, w2_scales), atol=2e-3, rtol=2e-2)

    x4 = torch.randn((4, 128), device=device, dtype=torch.bfloat16) * 0.1
    out4 = torch.empty_like(x4)
    ids4 = torch.zeros((4, 8), device=device, dtype=torch.int32)
    w4_scales = torch.ones((4, 8), device=device, dtype=torch.float32)
    eligible_experts.apply(out4, x4, w1, w2, w4_scales, ids4, act, 16, None, None, None, None, None, None, False)
    assert fallback_calls == [4]
    assert torch.all(out4 == 7.0)
