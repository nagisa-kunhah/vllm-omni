# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded, exact-shape CUDA graphs for the duplex worker's single execution stream."""

from collections import Counter
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any

import torch
from vllm.logger import init_logger

from vllm_omni.platforms.interface import pause_gc_during_capture

logger = init_logger(__name__)
Tensors = tuple[torch.Tensor, ...]
_CUDA_STREAM_TYPE = torch.cuda.Stream


@dataclass
class _Replay:
    graph: torch.cuda.CUDAGraph
    inputs: Tensors
    outputs: Tensors

    def run(self, args: Tensors) -> Tensors:
        for buf, arg in zip(self.inputs, args, strict=True):
            buf.copy_(arg)
        self.graph.replay()
        return tuple(out.clone(memory_format=torch.contiguous_format) for out in self.outputs)


class UnitGraphs:
    """Capture after two eager calls. Callers supply all non-tensor control flow in key."""

    def __init__(self, name: str, limit: int):
        self.name = name
        self.limit = limit
        self._graphs: dict[Hashable, _Replay] = {}
        self._seen: Counter = Counter()
        self._stream = None
        self._pool = None
        self._capture_disabled = False
        self.replays: int = 0
        self.warmups: int = 0
        self.warmup_first: int = 0
        self.warmup_second: int = 0
        self.captures: int = 0
        self.eager_fallbacks: Counter[str] = Counter()
        self.last_outcome: str = ""

    def _record_fallback(self, reason: str) -> None:
        self.eager_fallbacks[reason] += 1
        self.last_outcome = f"fallback:{reason}"

    def stats(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "limit": self.limit,
            "cached_graphs": len(self._graphs),
            "capture_disabled": self._capture_disabled,
            "replays": self.replays,
            "warmups": self.warmups,
            "warmup_first": self.warmup_first,
            "warmup_second": self.warmup_second,
            "captures": self.captures,
            "eager_fallbacks": dict(self.eager_fallbacks),
            "eager_fallbacks_total": sum(self.eager_fallbacks.values()),
        }

    def reset_stats(self) -> None:
        self.replays = 0
        self.warmups = 0
        self.warmup_first = 0
        self.warmup_second = 0
        self.captures = 0
        self.eager_fallbacks.clear()
        self.last_outcome = ""

    def run(self, key: Hashable, fn: Callable[..., Tensors], *args: torch.Tensor) -> Tensors:
        if not args:
            self._record_fallback("empty_args")
            return fn(*args)
        if any(not x.is_cuda for x in args):
            self._record_fallback("non_cuda_arg")
            return fn(*args)
        if torch.cuda.is_current_stream_capturing():
            self._record_fallback("stream_capturing")
            return fn(*args)
        signature = (key, tuple((x.shape, x.dtype, x.device) for x in args))
        entry = self._graphs.get(signature)
        if entry is None:
            if self._capture_disabled:
                self._record_fallback("capture_disabled")
                return fn(*args)
            if len(self._graphs) >= self.limit:
                self._record_fallback("cache_limit_reached")
                return fn(*args)
            if len(self._seen) >= 256:
                self._seen.clear()
            self._seen[signature] += 1
            count = self._seen[signature]
            if count == 1:
                self.warmups += 1
                self.warmup_first += 1
                self.last_outcome = "warmup_1"
                return fn(*args)
            device = args[0].device
            current = torch.cuda.current_stream(device)
            if self._stream is None or (isinstance(self._stream, _CUDA_STREAM_TYPE) and self._stream.device != device):
                self._stream = torch.cuda.Stream(device=device)
            if count == 2:
                self.warmups += 1
                self.warmup_second += 1
                self.last_outcome = "warmup_2"
                self._stream.wait_stream(current)
                try:
                    with torch.cuda.stream(self._stream):
                        if isinstance(self._stream, _CUDA_STREAM_TYPE):
                            for arg in args:
                                arg.record_stream(self._stream)
                        outputs = fn(*args)
                        if isinstance(current, _CUDA_STREAM_TYPE):
                            for out in outputs:
                                if isinstance(out, torch.Tensor) and out.is_cuda:
                                    out.record_stream(current)
                finally:
                    current.wait_stream(self._stream)
                return outputs
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            buffers = tuple(torch.empty_like(x, memory_format=torch.contiguous_format) for x in args)
            graph = torch.cuda.CUDAGraph()
            self._stream.wait_stream(current)
            inner_exc: BaseException | None = None
            try:
                try:
                    with torch.cuda.stream(self._stream), pause_gc_during_capture():
                        graph.capture_begin(pool=self._pool, capture_error_mode="thread_local")
                        try:
                            outputs = fn(*buffers)
                        except BaseException as exc:
                            inner_exc = exc
                            raise
                        finally:
                            try:
                                graph.capture_end()
                            except RuntimeError:
                                if inner_exc is None:
                                    raise
                finally:
                    current.wait_stream(self._stream)
            except RuntimeError as exc:
                if hasattr(graph, "reset"):
                    graph.reset()
                msg = str(exc).lower()
                if isinstance(exc, torch.OutOfMemoryError) or not any(
                    token in msg for token in ("captur", "cudagraph", "cuda graph")
                ):
                    raise
                self._capture_disabled = True
                self._record_fallback("capture_failed")
                logger.warning("Disabling MiniCPM-o 5.5 %s graph capture: %s", self.name, exc)
                return fn(*args)
            except BaseException:
                if hasattr(graph, "reset"):
                    graph.reset()
                raise
            entry = self._graphs[signature] = _Replay(graph, buffers, outputs)
            self.captures += 1
            self.last_outcome = "capture"
            logger.info(
                "Captured MiniCPM-o 5.5 %s graph %s (%d/%d)",
                self.name,
                tuple(args[0].shape),
                len(self._graphs),
                self.limit,
            )
            return entry.run(args)
        self.replays += 1
        self.last_outcome = "replay"
        return entry.run(args)
