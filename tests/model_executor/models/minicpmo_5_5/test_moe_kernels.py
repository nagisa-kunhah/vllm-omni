# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for MiniCPM-o 5.5 small-batch BF16 MoE kernels."""

from __future__ import annotations

import logging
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


@pytest.mark.skipif(not HAS_TRITON, reason="Triton is required")
def test_install_small_batch_bf16_moe_warns_when_zero_layers_wrapped(caplog: pytest.LogCaptureFixture) -> None:
    class _EmptyKernelMoELayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.quant_method = SimpleNamespace(moe_kernel=None)

    class _LegacyAttrMoELayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.quant_method = SimpleNamespace(moe_kernel=SimpleNamespace(experts=object()))

    model = nn.Sequential(_EmptyKernelMoELayer(), _LegacyAttrMoELayer())
    with caplog.at_level(logging.WARNING):
        wrapped = install_small_batch_bf16_moe(model, max_tokens=2)

    assert wrapped == 0
    assert model._small_batch_bf16_moe_stats["wrapped_layers"] == 0
    assert any("wrapped 0 layers" in record.getMessage() for record in caplog.records)


class _FakeFlashInferExperts:
    def __init__(self, fallback_calls: list[int], *, weight_quant_dtype=None, tp_size=1):
        self._fallback_calls = fallback_calls
        self.quant_config = SimpleNamespace(weight_quant_dtype=weight_quant_dtype)
        self.tp_size = tp_size
        self.ep_size = 1
        self.out_dtype = torch.bfloat16
        self.use_deepseek_fp8_block_scale = False
        self.gemm1_clamp_limit = None
        self.gemm1_alpha = None
        self.gemm1_beta = None

    def apply(self, output, hidden_states, *args):
        self._fallback_calls.append(hidden_states.shape[0])
        output.fill_(7.0)


_FakeFlashInferExperts.__name__ = "FlashInferExperts"


class _LazyMoEQuantMethod:
    def __init__(self, experts_factory) -> None:
        self.moe_kernel = None
        self._experts_factory = experts_factory

    def process_weights_after_loading(self) -> None:
        self.moe_kernel = SimpleNamespace(fused_experts=self._experts_factory())


class _LazyMoELayer(nn.Module):
    def __init__(self, experts_factory) -> None:
        super().__init__()
        self.quant_method = _LazyMoEQuantMethod(experts_factory)


@CUDA_TRITON
def test_install_small_batch_bf16_moe_populates_fused_experts_and_dispatches(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fallback_calls: list[int] = []
    eligible_experts = _FakeFlashInferExperts(fallback_calls)
    quantized_experts = _FakeFlashInferExperts(fallback_calls, weight_quant_dtype=torch.float8_e4m3fn)
    tp2_experts = _FakeFlashInferExperts(fallback_calls, tp_size=2)
    language_model = nn.Sequential(
        _LazyMoELayer(lambda: eligible_experts),
        _LazyMoELayer(lambda: quantized_experts),
        _LazyMoELayer(lambda: tp2_experts),
    )

    with caplog.at_level(logging.WARNING):
        assert install_small_batch_bf16_moe(language_model, max_tokens=2) == 0
    assert language_model._small_batch_bf16_moe_stats["wrapped_layers"] == 0
    assert any("wrapped 0 layers" in record.getMessage() for record in caplog.records)

    for layer in language_model:
        layer.quant_method.process_weights_after_loading()
        assert not hasattr(layer.quant_method.moe_kernel, "experts")

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert install_small_batch_bf16_moe(language_model, max_tokens=2) == 1
    assert language_model._small_batch_bf16_moe_stats["wrapped_layers"] == 1
    assert not any("wrapped 0 layers" in record.getMessage() for record in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert install_small_batch_bf16_moe(language_model, max_tokens=2) == 0
    assert language_model._small_batch_bf16_moe_stats["wrapped_layers"] == 1
    assert not any("wrapped 0 layers" in record.getMessage() for record in caplog.records)

    device = torch.device("cuda")
    w1 = torch.randn((16, 64, 128), device=device, dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((16, 128, 32), device=device, dtype=torch.bfloat16) * 0.05
    act = SimpleNamespace(name="SILU")

    for batch_size in (1, 2):
        x = torch.randn((batch_size, 128), device=device, dtype=torch.bfloat16) * 0.1
        out = torch.empty_like(x)
        ids = torch.stack([torch.randperm(16, device=device)[:8] for _ in range(batch_size)]).to(torch.int32)
        scales = torch.randn((batch_size, 8), device=device, dtype=torch.float32).softmax(dim=-1)
        eligible_experts.apply(out, x, w1, w2, scales, ids, act, 16, None, None, None, None, None, None, False)
        torch.testing.assert_close(out, _reference_bf16_routed_experts(x, w1, w2, ids, scales), atol=2e-3, rtol=2e-2)
    assert fallback_calls == []
    assert language_model._small_batch_bf16_moe_stats["fast_path_calls"] == 2
    assert language_model._small_batch_bf16_moe_stats["fallback_calls"] == 0

    for batch_size in (3, 4):
        x = torch.randn((batch_size, 128), device=device, dtype=torch.bfloat16) * 0.1
        out = torch.empty_like(x)
        ids = torch.zeros((batch_size, 8), device=device, dtype=torch.int32)
        scales = torch.ones((batch_size, 8), device=device, dtype=torch.float32)
        eligible_experts.apply(out, x, w1, w2, scales, ids, act, 16, None, None, None, None, None, None, False)
        assert torch.all(out == 7.0)
    assert fallback_calls == [3, 4]
    assert language_model._small_batch_bf16_moe_stats["fast_path_calls"] == 2
    assert language_model._small_batch_bf16_moe_stats["fallback_calls"] == 2


@pytest.mark.skipif(not HAS_TRITON, reason="Triton is required")
def test_thinker_process_weights_after_loading_installs_fast_path(
    caplog: pytest.LogCaptureFixture,
) -> None:
    try:
        from vllm_omni.model_executor.models.minicpmo_5_5.thinker import (
            MiniCPMO55OmniForConditionalGeneration,
        )
    except ImportError as exc:
        pytest.skip(f"thinker import requires newer vLLM runtime: {exc}")

    fallback_calls: list[int] = []
    eligible_experts = _FakeFlashInferExperts(fallback_calls)
    language_model = nn.Sequential(_LazyMoELayer(lambda: eligible_experts))
    cleared: list[bool] = []
    fake_model = SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config={
                "minicpmo_small_batch_bf16_moe": True,
                "minicpmo_small_batch_bf16_moe_max_tokens": 2,
            }
        ),
        thinker=SimpleNamespace(language_model=language_model),
        _minicpmo45_duplex_data_plane_helper=SimpleNamespace(clear_weight_caches=lambda: cleared.append(True)),
        _small_batch_bf16_moe_layers=0,
    )

    with caplog.at_level(logging.WARNING):
        MiniCPMO55OmniForConditionalGeneration.process_weights_after_loading(fake_model)
    assert fake_model._small_batch_bf16_moe_layers == 0
    assert any("wrapped 0 layers" in record.getMessage() for record in caplog.records)

    language_model[0].quant_method.process_weights_after_loading()
    assert not hasattr(language_model[0].quant_method.moe_kernel, "experts")

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        MiniCPMO55OmniForConditionalGeneration.process_weights_after_loading(fake_model)
    assert fake_model._small_batch_bf16_moe_layers == 1
    assert language_model._small_batch_bf16_moe_stats["wrapped_layers"] == 1
    assert len(cleared) == 2
    assert not any("wrapped 0 layers" in record.getMessage() for record in caplog.records)
