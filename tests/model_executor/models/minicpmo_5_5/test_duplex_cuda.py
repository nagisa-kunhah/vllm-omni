# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.config import DuplexOptions
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.sampling import UnitSampler
from vllm_omni.model_executor.models.minicpmo_5_5.graphs import UnitGraphs

pytestmark = [pytest.mark.core_model, pytest.mark.nvidia_only]


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_sampling_graph_preserves_draws_on_device():
    graphs = UnitGraphs("sampling test", 1)
    sampler = UnitSampler(0, 1, 2, 3, (), frozenset())
    options = DuplexOptions()
    rng = torch.Generator(device="cuda").manual_seed(9)
    eager = torch.Generator(device="cuda").manual_seed(42)
    replay = torch.Generator(device="cuda").manual_seed(42)
    for i in range(6):
        logits = torch.randn(248168, dtype=torch.bfloat16, device="cuda", generator=rng)
        logits[sampler.chunk_eos] = -torch.inf
        history = [4, 5, 6, 100 + i]
        token = sampler.text(logits, options, history, (), eager)
        assert sampler.text(logits, options, history, (), replay, graphs) == token
        assert torch.equal(eager.get_state(), replay.get_state())
    assert len(graphs._graphs) == 1


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_camera_replay_after_bicubic_filter_eviction():
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.vision import _bicubic_axis

    worker = object.__new__(MiniCPMO55Stage0DuplexRuntime)
    worker.device = torch.device("cuda")
    worker._camera_graphs = UnitGraphs("camera test", 1)
    grid = (4, 6)

    def upload(pixels):
        frame = {"pixel_values": [[pixels]], "camera_grid": grid, "tgt_sizes": [torch.tensor([grid])]}
        return worker._upload_camera_frame(frame)["pixel_values"][0][0]

    original = torch.arange(80 * 112 * 3).byte().reshape(80, 112, 3)
    for _ in range(3):
        upload(original)
    (replay,) = worker._camera_graphs._graphs.values()
    assert len(replay.inputs) == 5
    for size in range(120, 160):
        _bicubic_axis(size, 84, replay.inputs[0].device)
    changed = original.flip(0)
    actual = upload(changed)
    worker._camera_graphs = None
    expected = upload(changed)
    assert torch.equal(actual, expected)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_prefill_graph_distinguishes_padding_alias_from_absent_mask():
    from vllm.forward_context import ForwardContext, get_forward_context, override_forward_context

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.prefill import (
        FlashAttentionMetadata,
        GDNAttentionMetadata,
        PrefillGraphs,
    )

    graphs = PrefillGraphs(256)
    embeds = torch.ones(2, 4, device="cuda")
    positions = torch.arange(2, device="cuda")
    padding = torch.tensor([False, True], device="cuda")
    flash = FlashAttentionMetadata(
        num_actual_tokens=2,
        max_query_len=2,
        max_seq_len=2,
        max_dcp_context_kv_len=0,
        query_start_loc=torch.tensor([0, 2], device="cuda"),
        seq_lens=torch.tensor([2], device="cuda"),
        block_table=torch.zeros(1, 1, device="cuda"),
        slot_mapping=positions,
    )
    gdn = GDNAttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=2,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=2,
        has_initial_state=padding,
    )
    ctx = ForwardContext(no_compile_layers={}, attn_metadata={"attn": flash, "gdn": gdn}, slot_mapping={})

    def model(*, input_ids, positions, inputs_embeds):
        mask = get_forward_context().is_padding
        return inputs_embeds + 1 if mask is None else inputs_embeds.masked_fill(mask[:, None], 0)

    with override_forward_context(ctx):
        for _ in range(3):
            graphs.run(model, embeds, positions)
        ctx.is_padding = padding
        for _ in range(3):
            actual = graphs.run(model, embeds, positions)
            torch.testing.assert_close(actual, embeds.masked_fill(padding[:, None], 0))
        assert len(graphs.graphs._graphs) == 2
        padding.logical_not_()
        actual = graphs.run(model, embeds, positions)
        torch.testing.assert_close(actual, embeds.masked_fill(padding[:, None], 0))
        ctx.is_padding = None
        torch.testing.assert_close(graphs.run(model, embeds, positions), embeds + 1)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_unit_graphs_cuda_shared_pool_and_stream_isolation():
    graphs = UnitGraphs("cuda unit test", 4)
    x = torch.arange(16, dtype=torch.float32, device="cuda")
    y = torch.arange(32, dtype=torch.float32, device="cuda")

    def scale(t, factor):
        return (t * factor + 1.0,)

    for step in range(4):
        src = x + step
        (out,) = graphs.run("a", lambda t: scale(t, 2.0), src)
        torch.testing.assert_close(out, src * 2.0 + 1.0)
    pool_after_first = graphs._pool
    assert pool_after_first is not None and len(graphs._graphs) == 1

    for step in range(4):
        src = y + step
        (out,) = graphs.run("b", lambda t: scale(t, 3.0), src)
        torch.testing.assert_close(out, src * 3.0 + 1.0)
    assert graphs._pool is pool_after_first and len(graphs._graphs) == 2

    for step in range(2):
        graphs.run("fail", lambda t: (t + 1.0,), x)
    with pytest.raises(ValueError, match="boom"):
        graphs.run("fail", lambda t: (_ for _ in ()).throw(ValueError("boom")), x)
    assert not graphs._capture_disabled
    (replayed,) = graphs.run("a", lambda t: scale(t, 2.0), x + 10.0)
    torch.testing.assert_close(replayed, (x + 10.0) * 2.0 + 1.0)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_vision_graph_captures_and_replays_with_cpu_merger_sizes():
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.vision import encode_uniform_frames

    class _FakeEmbeddings(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embedding = torch.nn.Conv2d(3, 8, kernel_size=14, stride=14, bias=False)

        def forward(self, batch, *, patch_attention_mask, tgt_sizes):
            assert tgt_sizes.is_cuda
            projected = self.patch_embedding(batch).flatten(2).transpose(1, 2)
            pos = (tgt_sizes[:, :1] + tgt_sizes[:, 1:]).to(projected.dtype).unsqueeze(-1) * 0.01
            return projected + pos * patch_attention_mask.transpose(1, 2).to(projected.dtype)

    class _FakeViTMerger(torch.nn.Module):
        window_kernel_size = (2, 2)

        def __init__(self):
            super().__init__()
            self.layer_norm1 = torch.nn.LayerNorm(8)
            self.down = torch.nn.Linear(32, 8)

        def _apply_window_attention(self, x, h, w):
            return x * 0.5

        def _apply_mlp_downsample(self, x, h, w):
            return self.down(x.view(h // 2, 2, w // 2, 2, 8).permute(0, 2, 1, 3, 4).reshape(-1, 32))

    class _FakeMerger(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(32, 6)

        def forward(self, hidden_states, tgt_sizes):
            out = []
            for b in range(len(tgt_sizes)):
                h, w = tgt_sizes[b].tolist()
                hs = hidden_states[b, : h * w].reshape(h // 2, 2, w // 2, 2, -1)
                hs = hs.permute(0, 2, 1, 3, 4).reshape((h // 2) * (w // 2), -1)
                out.append(self.proj(hs))
            return out

    torch.manual_seed(7)
    embeddings = _FakeEmbeddings().cuda().bfloat16()
    vit_merger = _FakeViTMerger().cuda().bfloat16()
    merger = _FakeMerger().cuda().bfloat16()
    model = SimpleNamespace(
        config=SimpleNamespace(insert_layer_id=0),
        vpm=SimpleNamespace(
            embeddings=embeddings,
            encoder=SimpleNamespace(layers=[object(), object()]),
            post_layernorm=torch.nn.LayerNorm(8).cuda().bfloat16(),
        ),
        vit_merger=vit_merger,
        _run_vpm_layers=lambda layers, x, mask, varlen: x + 0.25,
        merger=merger,
    )
    graphs = UnitGraphs("vision cuda test", 2)
    sizes = torch.tensor([[4, 4], [4, 4]], dtype=torch.long)
    rng = torch.Generator(device="cuda").manual_seed(11)

    for step in range(4):
        frames = [torch.randn((3, 14, 14 * 16), dtype=torch.float32, device="cuda", generator=rng) for _ in range(2)]
        actual = encode_uniform_frames(model, frames, sizes, graphs)
        assert actual is not None and len(actual) == 2
        if step == 3:
            assert len(graphs._graphs) == 1
            eager = encode_uniform_frames(model, frames, sizes, UnitGraphs("eager ref", 0))
            assert eager is not None
            for got, want in zip(actual, eager, strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_prefill_graph_two_append_canvas_kv_and_gdn_state_parity():
    from vllm.forward_context import ForwardContext, get_forward_context, override_forward_context

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.canvas import Canvas, apply_canvas_positions
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.prefill import (
        FlashAttentionMetadata,
        GDNAttentionMetadata,
        PrefillGraphs,
    )

    img_start, img_end = 101, 102
    grid = (8, 8)
    patch_tokens = 4
    append1_ids = [1] * 200 + [img_start] + [9] * patch_tokens + [img_end] + [2] * 72
    append2_ids = [3] * 40 + [img_start] + [9] * patch_tokens + [img_end] + [4] * 39
    assert len(append1_ids) == 278
    assert len(append2_ids) == 85

    c1 = Canvas.build(0, 0, append1_ids, [grid], img_start, img_end)
    c2 = Canvas.build(len(append1_ids), c1.delta, append2_ids, [grid], img_start, img_end)
    pos_slices = (c1.slice(0, len(append1_ids)), c2.slice(len(append1_ids), len(append2_ids)))

    dim = 16
    num_slots = 512
    num_state_lines = 4
    rng = torch.Generator(device="cuda").manual_seed(123)
    w_k = torch.randn(dim, dim, device="cuda", generator=rng) * 0.1
    w_v = torch.randn(dim, dim, device="cuda", generator=rng) * 0.1
    w_s = torch.randn(dim, dim, device="cuda", generator=rng) * 0.1

    def make_state():
        return (
            torch.zeros(2, num_slots, dim, device="cuda"),
            torch.zeros(num_state_lines, 4, dim, device="cuda"),
            torch.zeros(num_state_lines, dim, dim, device="cuda"),
        )

    def make_model(kv_cache, conv_state, ssm_state):
        def model(*, input_ids, positions, inputs_embeds):
            fc = get_forward_context()
            slots = fc.slot_mapping["attn"]
            gmeta = fc.attn_metadata["gdn"]
            sidx = gmeta.prefill_state_indices.to(torch.long)
            pos_scale = positions.to(inputs_embeds.dtype).sum(dim=0, keepdim=True).T * 1e-3
            x = inputs_embeds + pos_scale
            k = x @ w_k
            v = x @ w_v
            kv_cache[0].index_copy_(0, slots, k)
            kv_cache[1].index_copy_(0, slots, v)
            has_init = gmeta.has_initial_state.to(x.dtype).view(1, 1, 1)
            prev_ssm = ssm_state.index_select(0, sidx) * has_init
            update = ((x.T @ (x @ w_s)) / x.shape[0]).unsqueeze(0)
            new_ssm = prev_ssm * 0.9 + update
            ssm_state.index_copy_(0, sidx, new_ssm)
            conv_state.index_copy_(0, sidx, x[-4:].unsqueeze(0))
            return x + (x @ new_ssm[0]) * 0.01

        return model

    def run_two_appends(graphs, kv_cache, conv_state, ssm_state, embeds_pair, slot_offset, state_line):
        model = make_model(kv_cache, conv_state, ssm_state)
        outs = []
        pos_out = []
        slot_out = []
        cursor = 0
        for step_idx, (embeds, canvas_slice) in enumerate(zip(embeds_pair, pos_slices, strict=True)):
            t = len(embeds)
            positions = torch.zeros((3, t), dtype=torch.long, device="cuda")
            apply_canvas_positions(positions, [{"canvas_positions": canvas_slice}], [t])
            slots = torch.arange(slot_offset + cursor, slot_offset + cursor + t, dtype=torch.long, device="cuda")
            cursor += t
            flash = FlashAttentionMetadata(
                num_actual_tokens=t,
                max_query_len=t,
                max_seq_len=cursor,
                max_dcp_context_kv_len=0,
                query_start_loc=torch.tensor([0, t], dtype=torch.int32, device="cuda"),
                seq_lens=torch.tensor([cursor], dtype=torch.int32, device="cuda"),
                block_table=torch.zeros((1, 32), dtype=torch.int32, device="cuda"),
                slot_mapping=slots,
            )
            gdn = GDNAttentionMetadata(
                num_prefills=1,
                num_prefill_tokens=t,
                num_decodes=0,
                num_decode_tokens=0,
                num_spec_decodes=0,
                num_spec_decode_tokens=0,
                num_actual_tokens=t,
                has_initial_state=torch.tensor([step_idx > 0], dtype=torch.bool, device="cuda"),
                prefill_state_indices=torch.tensor([state_line], dtype=torch.int32, device="cuda"),
            )
            ctx = ForwardContext(
                no_compile_layers={},
                attn_metadata={"attn": flash, "gdn": gdn},
                slot_mapping={"attn": slots},
            )
            with override_forward_context(ctx):
                if graphs is not None:
                    out = graphs.run(model, embeds, positions, [t])
                    assert out is not None
                else:
                    out = model(input_ids=None, positions=positions, inputs_embeds=embeds)
            outs.append(out.clone())
            pos_out.append(positions.clone())
            slot_out.append(slots.clone())
        return outs, pos_out, slot_out

    graphs = PrefillGraphs(32768)
    g_kv, g_conv, g_ssm = make_state()
    for warm_i in range(3):
        warm_pair = (
            torch.randn(278, dim, device="cuda", generator=rng),
            torch.randn(85, dim, device="cuda", generator=rng),
        )
        run_two_appends(graphs, g_kv, g_conv, g_ssm, warm_pair, slot_offset=0, state_line=warm_i % 2)
    assert graphs.stats()["captures"] == 2
    assert graphs.stats()["cached_graphs"] == 2

    target_pair = (
        torch.randn(278, dim, device="cuda", generator=rng),
        torch.randn(85, dim, device="cuda", generator=rng),
    )
    g_kv.zero_()
    g_conv.zero_()
    g_ssm.zero_()
    g_outs, g_pos, g_slots = run_two_appends(graphs, g_kv, g_conv, g_ssm, target_pair, slot_offset=64, state_line=2)
    assert graphs.stats()["replays"] == 2

    e_kv, e_conv, e_ssm = make_state()
    e_outs, e_pos, e_slots = run_two_appends(None, e_kv, e_conv, e_ssm, target_pair, slot_offset=64, state_line=2)

    for idx in range(2):
        assert torch.equal(g_pos[idx], e_pos[idx])
        assert torch.equal(g_slots[idx], e_slots[idx])
        torch.testing.assert_close(g_outs[idx], e_outs[idx], rtol=1e-5, atol=1e-5)
    all_slots = torch.cat(e_slots)
    torch.testing.assert_close(g_kv[:, all_slots], e_kv[:, all_slots], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g_conv[2], e_conv[2], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g_ssm[2], e_ssm[2], rtol=1e-5, atol=1e-5)
