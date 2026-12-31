"""Apply temporary benchmark/parity instrumentation to remote thinker.py."""

from pathlib import Path

THINKER = Path("/workspace/vllm-omni/vllm_omni/model_executor/models/minicpmo_5_5/thinker.py")
src = THINKER.read_text()

OLD_INIT = "            self._prefill_graphs = PrefillGraphs(mc.max_model_len)"
NEW_INIT = """            import os as _os
            _mql = int(_os.environ.get("VLLM_OMNI_P02_MAX_QUERY_LEN", "1024"))
            self._prefill_graphs = PrefillGraphs(mc.max_model_len, max_query_len=_mql)"""

OLD_FWD = """        if self._prefill_graphs is not None and intermediate_tensors is None:
            hidden = self._prefill_graphs.run(self.thinker, inputs_embeds, positions, seq_token_counts)
            if hidden is not None:
                return hidden
        return self.thinker(
            input_ids=None if inputs_embeds is not None else input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )"""

NEW_FWD = """        import json as _json
        import os as _os
        import time as _time
        from pathlib import Path as _Path
        from vllm.forward_context import get_forward_context as _get_fc
        from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata as _FlashMeta
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata as _GdnMeta

        _trace_path = _os.environ.get("VLLM_OMNI_P02_TRACE_FILE")
        _parity_dir = _os.environ.get("VLLM_OMNI_P02_PARITY_DIR")
        _probe_active = (
            bool(_trace_path or _parity_dir)
            and inputs_embeds is not None
            and len(inputs_embeds) > 1
            and intermediate_tensors is None
            and not torch.cuda.is_current_stream_capturing()
        )
        _alloc_b = _res_b = _t0 = 0.0
        _prev_fb = None
        if _probe_active:
            torch.cuda.synchronize()
            _alloc_b = torch.cuda.memory_allocated() / (1024 * 1024)
            _res_b = torch.cuda.memory_reserved() / (1024 * 1024)
            if self._prefill_graphs is not None:
                _prev_fb = dict(self._prefill_graphs._eager_fallbacks)
            _t0 = _time.perf_counter()

        _hidden = None
        _outcome = "eager_disabled"
        if self._prefill_graphs is not None and intermediate_tensors is None:
            _hidden = self._prefill_graphs.run(self.thinker, inputs_embeds, positions, seq_token_counts)
            if _hidden is not None:
                _outcome = self._prefill_graphs.graphs.last_outcome
            elif _probe_active:
                _cur_fb = dict(self._prefill_graphs._eager_fallbacks)
                _diff_r = [k for k, v in _cur_fb.items() if v > (_prev_fb or {}).get(k, 0)]
                _outcome = f"fallback:{_diff_r[0]}" if _diff_r else self._prefill_graphs.graphs.last_outcome
        if _hidden is None:
            _hidden = self.thinker(
                input_ids=None if inputs_embeds is not None else input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
            )

        if _probe_active:
            torch.cuda.synchronize()
            _dur_ms = (_time.perf_counter() - _t0) * 1000.0
            _alloc_a = torch.cuda.memory_allocated() / (1024 * 1024)
            _res_a = torch.cuda.memory_reserved() / (1024 * 1024)
            if _trace_path:
                _rec = {
                    "ts": round(_time.time(), 4),
                    "tokens": int(len(inputs_embeds)),
                    "lengths": [int(x) for x in seq_token_counts] if seq_token_counts is not None else [],
                    "outcome": _outcome,
                    "dur_ms": round(_dur_ms, 3),
                    "alloc_before_mb": round(_alloc_b, 2),
                    "alloc_after_mb": round(_alloc_a, 2),
                    "alloc_delta_mb": round(_alloc_a - _alloc_b, 2),
                    "res_before_mb": round(_res_b, 2),
                    "res_after_mb": round(_res_a, 2),
                    "res_delta_mb": round(_res_a - _res_b, 2),
                    "cached_graphs": len(self._prefill_graphs.graphs._graphs) if self._prefill_graphs else 0,
                }
                with open(_trace_path, "a", encoding="utf-8") as _f:
                    _f.write(_json.dumps(_rec) + "\\n")
            _stats_path = _os.environ.get("VLLM_OMNI_P02_STATS_FILE")
            if _stats_path and self._prefill_graphs is not None:
                _Path(_stats_path).write_text(_json.dumps(self._prefill_graphs.stats(), indent=2), encoding="utf-8")
            if _parity_dir:
                _trig = _Path(_parity_dir) / "dump_next.txt"
                if _trig.exists():
                    _tag = _trig.read_text(encoding="utf-8").strip()
                    _trig.unlink(missing_ok=True)
                    _ctx = _get_fc()
                    _meta = _ctx.attn_metadata if isinstance(_ctx.attn_metadata, dict) else {}
                    _slots = _ctx.slot_mapping if isinstance(_ctx.slot_mapping, dict) else {}
                    _layers = _ctx.no_compile_layers if isinstance(_ctx.no_compile_layers, dict) else {}
                    _kv_dump = {}
                    _gdn_dump = {}
                    for _lname, _lmod in _layers.items():
                        _lmeta = _meta.get(_lname)
                        _kvc = getattr(_lmod, "kv_cache", None)
                        if isinstance(_lmeta, _FlashMeta) and _kvc is not None:
                            _s = _slots.get(_lname, _lmeta.slot_mapping)
                            _t = _kvc[0] if isinstance(_kvc, (list, tuple)) else _kvc
                            if isinstance(_t, torch.Tensor) and isinstance(_s, torch.Tensor):
                                _valid = _s[_s >= 0]
                                if _t.ndim == 5 and _t.shape[0] == 2:
                                    _k = _t[0].reshape(-1, *_t.shape[3:])[_valid].detach().cpu().clone()
                                    _v = _t[1].reshape(-1, *_t.shape[3:])[_valid].detach().cpu().clone()
                                    _kv_dump[_lname] = {"k": _k, "v": _v, "cache_shape": list(_t.shape)}
                                elif _t.ndim == 4 and _t.shape[1] == 2:
                                    _bs = _t.shape[2]
                                    _bi = _valid // _bs
                                    _oi = _valid % _bs
                                    _k = _t[_bi, 0, _oi, :].detach().cpu().clone()
                                    _v = _t[_bi, 1, _oi, :].detach().cpu().clone()
                                    _kv_dump[_lname] = {"k": _k, "v": _v, "cache_shape": list(_t.shape)}
                                elif _t.ndim >= 3:
                                    _kv_dump[_lname] = {"raw": _t.reshape(-1, *_t.shape[2:])[_valid].detach().cpu().clone(), "cache_shape": list(_t.shape)}
                        elif isinstance(_lmeta, _GdnMeta) and _kvc is not None:
                            _sidx = _lmeta.prefill_state_indices
                            if _sidx is None:
                                _sidx = _lmeta.non_spec_state_indices_tensor
                            if isinstance(_kvc, (list, tuple)) and len(_kvc) >= 2 and isinstance(_sidx, torch.Tensor):
                                _conv = _kvc[0][_sidx].detach().cpu().clone()
                                _ssm = _kvc[1][_sidx].detach().cpu().clone()
                                _gdn_dump[_lname] = {
                                    "state_indices": _sidx.detach().cpu().clone(),
                                    "conv_state": _conv,
                                    "ssm_state": _ssm,
                                }
                    _snap = {
                        "tag": _tag,
                        "outcome": _outcome,
                        "tokens": int(len(inputs_embeds)),
                        "lengths": [int(x) for x in seq_token_counts] if seq_token_counts is not None else [],
                        "positions": positions.detach().cpu().clone(),
                        "hidden": _hidden.detach().cpu().clone(),
                        "slot_mapping": {k: v.detach().cpu().clone() for k, v in _slots.items() if isinstance(v, torch.Tensor)},
                        "kv_layers": _kv_dump,
                        "gdn_layers": _gdn_dump,
                    }
                    torch.save(_snap, _Path(_parity_dir) / f"{_tag}.pt")
        return _hidden"""

assert OLD_INIT in src, "OLD_INIT not found"
assert OLD_FWD in src, "OLD_FWD not found"
src = src.replace(OLD_INIT, NEW_INIT, 1).replace(OLD_FWD, NEW_FWD, 1)
THINKER.write_text(src)
print("PATCHED_THINKER_OK")
