# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Replay short, fixed-layout Qwen3.5 duplex prefills after Canvas and encoder preparation."""

from collections import Counter
from dataclasses import asdict, dataclass, fields, replace
from typing import Any

import torch
from vllm.forward_context import get_forward_context, override_forward_context
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from ..graphs import UnitGraphs

DEFAULT_MAX_QUERY_LEN = 1024
DEFAULT_MAX_BATCH = 8
DEFAULT_MAX_TOKENS = 2048
DEFAULT_GRAPH_LIMIT = 24


@dataclass(frozen=True)
class PrefillLayout:
    tokens: int
    batch: int
    lengths: tuple[int, ...]
    max_query_len: int | None
    block_table_shape: tuple[int, ...] | None = None


def _extract_layout(groups, tokens: int, lengths: tuple[int, ...]) -> PrefillLayout:
    flash = next((g for g in groups if isinstance(g, FlashAttentionMetadata)), None)
    if flash is None:
        return PrefillLayout(
            tokens=tokens,
            batch=len(lengths),
            lengths=lengths,
            max_query_len=None,
            block_table_shape=None,
        )
    batch = int(flash.seq_lens.numel()) if isinstance(flash.seq_lens, torch.Tensor) else len(lengths)
    resolved_lengths = lengths
    if not resolved_lengths and batch > 0 and batch * flash.max_query_len == tokens:
        resolved_lengths = (int(flash.max_query_len),) * batch
    block_table = getattr(flash, "block_table", None)
    bt_shape = tuple(block_table.shape) if isinstance(block_table, torch.Tensor) else None
    return PrefillLayout(
        tokens=tokens,
        batch=batch,
        lengths=resolved_lengths,
        max_query_len=int(flash.max_query_len),
        block_table_shape=bt_shape,
    )


def _prefill_ineligibility_reason(
    groups,
    tokens,
    lengths=(),
    *,
    max_query_len: int = DEFAULT_MAX_QUERY_LEN,
    max_batch: int = DEFAULT_MAX_BATCH,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> str | None:
    flash = next((g for g in groups if isinstance(g, FlashAttentionMetadata)), None)
    if flash is None:
        return "no_flash_metadata"
    if flash.max_query_len <= 1:
        return "query_len_too_short"
    if flash.max_query_len > max_query_len:
        return "query_len_too_long"
    batch = flash.seq_lens.numel()
    if not 1 <= batch <= max_batch:
        return "batch_out_of_range"
    if tokens > max_tokens:
        return "tokens_too_many"
    if batch * flash.max_query_len != tokens:
        if len(lengths) != batch:
            return "unequal_lengths_missing_counts"
        if min(lengths) <= 1:
            return "unequal_lengths_has_decode"
        if sum(lengths) != tokens or max(lengths) != flash.max_query_len:
            return "unequal_lengths_sum_mismatch"
    has_gdn = False
    for group in groups:
        if getattr(group, "num_actual_tokens", None) != tokens:
            return "actual_tokens_mismatch"
        if isinstance(group, GDNAttentionMetadata):
            has_gdn = True
            if (
                group.num_prefills != batch
                or group.num_prefill_tokens != tokens
                or group.num_decodes
                or getattr(group, "num_decode_tokens", 0)
                or group.num_spec_decodes
                or getattr(group, "num_spec_decode_tokens", 0)
            ):
                return "gdn_mixed_decode_or_spec"
            if (
                group.checkpoint is not None
                or getattr(group, "flashinfer_checkpoint_plan", None) is not None
                or group.aiter_prefill_metadata is not None
                or getattr(group, "write_pos_d", None) is not None
                or getattr(group, "is_flush_d", None) is not None
                or getattr(group, "replayssm_seq_lens_d", None) is not None
                or getattr(group, "non_spec_query_lens_cpu", None) is not None
            ):
                return "gdn_unsupported_metadata"
        elif isinstance(group, FlashAttentionMetadata):
            if group.causal is not True:
                return "flash_non_causal"
            if group.max_query_len != flash.max_query_len:
                return "flash_query_len_mismatch"
            if (
                getattr(group, "max_dcp_context_kv_len", None) not in (None, 0)
                or group.dcp_context_kv_lens is not None
                or group.mm_prefix_query_range_tensor is not None
                or getattr(group, "rswa_prefix_lens", None) is not None
                or getattr(group, "rswa_window", None) is not None
                or getattr(group, "rswa_window_tensor", None) is not None
            ):
                return "flash_unsupported_metadata"
        else:
            return "unsupported_attention_backend"
    if not has_gdn:
        return "missing_gdn_metadata"
    return None


def _eligible_prefill(
    groups,
    tokens,
    lengths=(),
    *,
    max_query_len: int = DEFAULT_MAX_QUERY_LEN,
    max_batch: int = DEFAULT_MAX_BATCH,
    max_tokens: int = DEFAULT_MAX_TOKENS,
):
    return (
        _prefill_ineligibility_reason(
            groups,
            tokens,
            lengths,
            max_query_len=max_query_len,
            max_batch=max_batch,
            max_tokens=max_tokens,
        )
        is None
    )


class PrefillGraphs:
    """Specialize to a batch layout, never to a request, context length, or cache slot."""

    def __init__(
        self,
        max_model_len,
        limit: int = DEFAULT_GRAPH_LIMIT,
        *,
        max_query_len: int = DEFAULT_MAX_QUERY_LEN,
        max_batch: int = DEFAULT_MAX_BATCH,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ):
        self.max_model_len = max_model_len
        self.max_query_len = min(max_query_len, max_model_len) if max_model_len else max_query_len
        self.max_batch = max_batch
        self.max_tokens = max_tokens
        self.graphs = UnitGraphs("hybrid prefill", limit)
        self._eager_fallbacks: Counter[str] = Counter()
        self._missed_layouts: Counter[tuple[str, PrefillLayout]] = Counter()
        self._cpu_metadata_fields: Counter[str] = Counter()

    def _record_fallback(
        self,
        reason: str,
        layout: PrefillLayout | None = None,
        *,
        track_layout: bool = True,
    ) -> None:
        self._eager_fallbacks[reason] += 1
        if track_layout and layout is not None:
            self._missed_layouts[(reason, layout)] += 1

    def stats(self) -> dict[str, Any]:
        unit = self.graphs.stats()
        combined_fallbacks = Counter(self._eager_fallbacks)
        combined_fallbacks.update(unit["eager_fallbacks"])
        ranked_misses = [
            {"reason": reason, "layout": asdict(layout), "count": count}
            for (reason, layout), count in self._missed_layouts.most_common()
        ]
        return {
            "cached_graphs": unit["cached_graphs"],
            "graph_limit": unit["limit"],
            "capture_disabled": unit["capture_disabled"],
            "replays": unit["replays"],
            "warmups": unit["warmups"],
            "warmup_first": unit["warmup_first"],
            "warmup_second": unit["warmup_second"],
            "captures": unit["captures"],
            "eager_fallbacks_by_reason": dict(combined_fallbacks),
            "eager_fallbacks_total": sum(combined_fallbacks.values()),
            "cpu_metadata_fields": dict(self._cpu_metadata_fields),
            "missed_layouts": ranked_misses,
            "most_frequent_missed_layout": ranked_misses[0] if ranked_misses else None,
        }

    def reset_stats(self) -> None:
        self.graphs.reset_stats()
        self._eager_fallbacks.clear()
        self._missed_layouts.clear()
        self._cpu_metadata_fields.clear()

    def run(self, model, embeds, positions, seq_token_counts=None):
        lengths = tuple(int(c) for c in seq_token_counts) if seq_token_counts is not None else ()
        if embeds is None:
            self._record_fallback("no_embeds", track_layout=False)
            return None
        tokens = len(embeds)
        if not embeds.is_cuda:
            self._record_fallback(
                "non_cuda_embeds",
                PrefillLayout(tokens=tokens, batch=len(lengths), lengths=lengths, max_query_len=None),
            )
            return None
        if tokens <= 1:
            self._record_fallback("single_token", track_layout=False)
            return None
        if torch.cuda.is_current_stream_capturing():
            self._record_fallback(
                "stream_capturing",
                PrefillLayout(tokens=tokens, batch=len(lengths), lengths=lengths, max_query_len=None),
            )
            return None
        ctx = get_forward_context()
        meta = ctx.attn_metadata
        slots = ctx.slot_mapping
        if (
            not isinstance(meta, dict)
            or not isinstance(slots, dict)
            or ctx.dp_metadata is not None
            or ctx.ubatch_slices is not None
        ):
            self._record_fallback(
                "invalid_forward_context",
                PrefillLayout(tokens=tokens, batch=len(lengths), lengths=lengths, max_query_len=None),
            )
            return None
        groups = list({id(g): g for g in meta.values()}.values())
        layout_info = _extract_layout(groups, tokens, lengths)
        reason = _prefill_ineligibility_reason(
            groups,
            tokens,
            lengths,
            max_query_len=self.max_query_len,
            max_batch=self.max_batch,
            max_tokens=self.max_tokens,
        )
        if reason is not None:
            self._record_fallback(reason, layout_info)
            return None
        if not lengths:
            flash = next(g for g in groups if isinstance(g, FlashAttentionMetadata))
            lengths = (flash.max_query_len,) * flash.seq_lens.numel()

        buffers = {}
        cpu_fields: list[str] = []

        def index(tensor, field_name: str):
            if not tensor.is_cuda:
                cpu_fields.append(field_name)
            return buffers.setdefault(id(tensor), (len(buffers), tensor))[0]

        binding = []
        for group in groups:
            binding.append(
                {
                    f.name: index(t, f"{type(group).__name__}.{f.name}")
                    for f in fields(group)
                    if f.name != "scheduler_metadata" and isinstance(t := getattr(group, f.name), torch.Tensor)
                }
            )
        slot_ids = {name: index(t, f"slot_mapping.{name}") for name, t in slots.items()}
        pad_id = index(ctx.is_padding, "is_padding") if ctx.is_padding is not None else None
        if cpu_fields:
            for name in dict.fromkeys(cpu_fields):
                self._cpu_metadata_fields[name] += 1
            self._record_fallback("cpu_metadata_tensor", layout_info)
            return None
        layer_groups = {id(group): i for i, group in enumerate(groups)}
        layout = {name: layer_groups[id(group)] for name, group in meta.items()}
        bindings = tuple(tuple(b.items()) for b in binding)
        key = (lengths, tuple(layout.items()), tuple(slot_ids.items()), pad_id, bindings)

        def forward(x, pos, *args):
            static = []
            for group, indices in zip(groups, binding, strict=True):
                updates = {name: args[i] for name, i in indices.items()}
                if isinstance(group, FlashAttentionMetadata):
                    updates.update(max_seq_len=self.max_model_len, max_num_splits=1, scheduler_metadata=None)
                elif group.nums_dict is not None:
                    updates["nums_dict"] = {
                        n: dict(
                            info,
                            batch_ptr=updates["batch_ptr"],
                            token_chunk_offset_ptr=updates["token_chunk_offset_ptr"],
                        )
                        for n, info in group.nums_dict.items()
                    }
                static.append(replace(group, **updates))
            current = replace(
                ctx,
                attn_metadata={name: static[i] for name, i in layout.items()},
                slot_mapping={name: args[i] for name, i in slot_ids.items()},
                is_padding=args[pad_id] if pad_id is not None else None,
            )
            with override_forward_context(current):
                return (model(input_ids=None, positions=pos, inputs_embeds=x),)

        result = self.graphs.run(key, forward, embeds, positions, *(t for _, t in buffers.values()))[0]
        outcome = self.graphs.last_outcome
        if outcome.startswith("fallback:"):
            self._missed_layouts[(outcome.split(":", 1)[1], layout_info)] += 1
        return result
