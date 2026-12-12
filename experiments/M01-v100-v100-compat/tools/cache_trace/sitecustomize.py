"""Opt-in runtime observer for native M01 checkpoint/match behavior."""
import hashlib
import json
import os
import time

if os.environ.get("M01_CACHE_TRACE") == "1":
    _path = os.environ.get("M01_CACHE_TRACE_FILE", "/tmp/m01-cache-trace.jsonl")

    def _emit(event, **fields):
        record = {"ts": time.time(), "pid": os.getpid(), "event": event, **fields}
        line = json.dumps(record, default=str)
        fd = os.open(_path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
        try:
            os.write(fd, (line + "\n").encode())
        finally:
            os.close(fd)

    try:
        from sglang.srt.managers.scheduler_components.invariant_checker import SchedulerInvariantChecker
        from sglang.srt.mem_cache.base_prefix_cache import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        _original_init = UnifiedRadixCache.__init__
        _original_checkpoint = UnifiedRadixCache._checkpoint_into_tree
        _original_match = UnifiedRadixCache.match_prefix
        _original_idle_check = SchedulerInvariantChecker._check_idle_pools
        _last_pool_snapshot = [None]

        def _tree_snapshot(cache):
            tree = cache.tree_core
            nodes = tree._collect_all_nodes()
            rows = []
            for node in nodes:
                if node is tree.root_node:
                    continue
                full_data = node.component_data[ComponentType.FULL]
                mamba_data = node.component_data[ComponentType.MAMBA]
                full = full_data.value
                mamba = mamba_data.value
                if full is None and mamba is None:
                    continue
                ids = list(node.key.token_ids)
                slot = None
                if mamba is not None:
                    slot = mamba.detach().cpu().reshape(-1).tolist()
                rows.append({
                    "node_id": node.id,
                    "key_piece_len": len(ids),
                    "token_prefix": ids[:8],
                    "full_kv_len": 0 if full is None else len(full),
                    "full_device": full is not None,
                    "mamba_state_slot": slot,
                    "mamba_device": mamba is not None,
                    "lock_full": full_data.lock_ref,
                    "lock_mamba": mamba_data.lock_ref,
                })
            return rows

        def _init(self, params):
            _original_init(self, params)
            _emit("cache_init", page_size=self.page_size,
                  components=[str(k) for k in self.components],
                  tree_backend=self._tree_core_backend,
                  checkpoint_level=getattr(self.components.get(ComponentType.MAMBA), "checkpoints_level", None),
                  mamba_extra_buffer=self.enable_mamba_extra_buffer)

        def _checkpoint(self, req, *, up_to, **kwargs):
            before = {
                "rid": req.rid,
                "up_to": up_to,
                "finished": req.finished(),
                "token_ids_len": len(req.full_untruncated_fill_ids),
                "origin_input_len": len(req.origin_input_ids),
                "cache_protected_len": req.kv.cache_protected_len,
                "cache_inserted_len": req.kv.cache_inserted_len,
                "mamba_last_track_seqlen": getattr(req.kv, "mamba_last_track_seqlen", None),
                "mamba_prev_track_seqlen": getattr(req.kv, "mamba_prev_track_seqlen", None),
            }
            _emit("checkpoint_begin", **before)
            try:
                result = _original_checkpoint(self, req, up_to=up_to, **kwargs)
            except BaseException as exc:
                _emit("checkpoint_error", rid=req.rid, error=repr(exc))
                raise
            rows = _tree_snapshot(self)
            _emit("checkpoint_end", rid=req.rid, up_to=up_to,
                  cache_protected_len=req.kv.cache_protected_len,
                  cache_inserted_len=req.kv.cache_inserted_len,
                  nodes=rows)
            return result

        def _match(self, params):
            key = list(params.key.token_ids)
            token_bytes = b"".join(int(v).to_bytes(8, "little", signed=True) for v in key)
            salt = getattr(params.req, "cache_salt", None)
            _emit("match_begin", key_len=len(key),
                  key_sha256=hashlib.sha256(token_bytes).hexdigest(),
                  token_prefix=key[:8],
                  req_rid=None if params.req is None else params.req.rid,
                  cache_salt=salt,
                  nodes=_tree_snapshot(self))
            try:
                result = _original_match(self, params)
            except BaseException as exc:
                _emit("match_error", key_len=len(key), error=repr(exc))
                raise
            _emit("match_end", key_len=len(key),
                  full_kv_hit_length=result.full_kv_hit_length,
                  device_prefix_len=result.device_prefix_len,
                  last_device_node=result.last_device_node,
                  best_match_node=result.best_match_node,
                  nodes=_tree_snapshot(self))
            return result

        def _idle_check(checker):
            ps = checker.pool_stats_observer.get_pool_stats()
            full_protected = (checker.tree_cache.full_protected_size()
                              if checker.tree_cache.supports_mamba()
                              else checker.tree_cache.protected_size())
            snapshot = {
                "full_capacity": ps.full_capacity,
                "full_available": ps.full_available_size,
                "full_evictable": ps.full_evictable_size,
                "full_protected": full_protected,
                "full_session_held": checker.pool_stats_observer.session_held_tokens(),
                "mamba_capacity": ps.mamba_capacity,
                "mamba_available": ps.mamba_available_size,
                "mamba_evictable": ps.mamba_evictable_size,
                "mamba_session_held": checker.pool_stats_observer.session_held_mamba_slots(),
                "req_free": len(checker.req_to_token_pool.free_slots),
                "req_size": checker.req_to_token_pool.size + getattr(checker.req_to_token_pool, "pre_alloc_size", 0),
                "windows": [
                    {
                        "name": w.name,
                        "capacity": w.capacity,
                        "available": w.available_size,
                        "evictable": w.evictable_size,
                        "num_used": w.num_used,
                    }
                    for w in ps.windows
                ],
            }
            if snapshot != _last_pool_snapshot[0]:
                _emit("idle_pool_snapshot", pools=snapshot)
                _last_pool_snapshot[0] = snapshot
            return _original_idle_check(checker)

        import dataclasses
        UnifiedRadixCache.__init__ = _init
        UnifiedRadixCache._checkpoint_into_tree = _checkpoint
        UnifiedRadixCache.match_prefix = _match
        SchedulerInvariantChecker._check_idle_pools = _idle_check
        _emit("observer_installed", path=_path)
    except Exception as _exc:
        _emit("observer_install_error", error=repr(_exc))
