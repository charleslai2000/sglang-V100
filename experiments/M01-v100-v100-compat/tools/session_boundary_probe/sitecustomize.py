"""Opt-in, process-local request/session boundary trace for M01 diagnosis.

Enabled only when M01_SESSION_BOUNDARY_TRACE points to a JSONL path. This
observer does not change return values or scheduling behavior.
"""
import json
import os
import threading
import time

_path = os.environ.get("M01_SESSION_BOUNDARY_TRACE")
if _path:
    _lock = threading.Lock()

    def _emit(boundary, **fields):
        record = {
            "ts": time.time(),
            "pid": os.getpid(),
            "process": __import__("multiprocessing").current_process().name,
            "boundary": boundary,
            **fields,
        }
        data = (json.dumps(record, default=str, separators=(",", ":")) + "\n").encode()
        with _lock:
            fd = os.open(_path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)

    try:
        from sglang.srt.managers.tokenizer_manager import TokenizerManager
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.scheduler_components.request_receiver import (
            SchedulerRequestReceiver,
        )
        from sglang.srt.session.session_controller import Session, SessionController

        _dispatch = TokenizerManager._dispatch_to_scheduler
        _async_dispatch = TokenizerManager._async_dispatch_to_scheduler
        _send_one = TokenizerManager._send_one_request
        _recv = SchedulerRequestReceiver._pull_raw_reqs
        _open = SessionController.open
        _create_req = Session.create_req
        _finish_req = Session.finish_req
        _abort_req = Session.abort_req
        _allocatable = Scheduler.get_num_allocatable_reqs

        def _describe(obj):
            kind = type(obj).__name__
            params = getattr(obj, "session_params", None)
            return {
                "kind": kind,
                "rid": getattr(obj, "rid", None),
                "session_id": getattr(obj, "session_id", None)
                or getattr(params, "id", None),
                "input_tokens": len(getattr(obj, "input_ids", ()) or ()),
            }

        def dispatch(self, obj):
            result = _dispatch(self, obj)
            if type(obj).__name__ in ("TokenizedGenerateReqInput", "BatchTokenizedGenerateReqInput"):
                _emit("tokenizer_dispatch_return", **_describe(obj))
            return result

        async def send_one(self, obj):
            try:
                result = await _send_one(self, obj)
            except BaseException as exc:
                _emit("tokenizer_send_one_error", **_describe(obj), error=repr(exc))
                raise
            state = self.rid_to_state.get(getattr(obj, "rid", None))
            _emit("tokenizer_send_one_complete", **_describe(obj),
                  state_type=type(state).__name__ if state is not None else None,
                  state_fields=list(vars(state)) if state is not None else [])
            return result

        async def async_dispatch(self, obj):
            result = await _async_dispatch(self, obj)
            _emit("tokenizer_async_dispatch_return", **_describe(obj))
            return result

        def pull(self):
            result = _recv(self)
            if result:
                _emit("scheduler_pull", count=len(result),
                      requests=[_describe(item) for item in result])
            return result

        def open_session(self, req):
            result = _open(self, req)
            _emit("scheduler_session_open", session_id=getattr(req, "session_id", None),
                  success=getattr(result, "success", None))
            return result

        def create_req(self, req, *args, **kwargs):
            params = req.session_params
            before = self._inflight
            try:
                result = _create_req(self, req, *args, **kwargs)
            except BaseException as exc:
                _emit("scheduler_session_create_error", session_id=params.id,
                      rid=req.rid, inflight_before=before, error=repr(exc))
                raise
            _emit("scheduler_session_create", session_id=params.id, rid=req.rid,
                  inflight_before=before, inflight_after=self._inflight,
                  turns=len(self.turns), aborted=result.finished(),
                  input_tokens=len(result.origin_input_ids))
            return result

        def finish_req(self, req):
            _finish_req(self, req)
            _emit("scheduler_session_finish", session_id=getattr(self, "session_id", None),
                  rid=req.rid, inflight_after=self._inflight, turns=len(self.turns))

        def abort_req(self):
            _abort_req(self)
            _emit("scheduler_session_abort", inflight_after=self._inflight,
                  turns=len(self.turns))

        _last_sched_snapshot = [None]

        def allocatable(self, running_bs, *args, **kwargs):
            result = _allocatable(self, running_bs, *args, **kwargs)
            pool = self.req_to_token_pool
            sessions = getattr(self.session_controller, "sessions", {})
            turn_reqs = [req for session in sessions.values() for req in session.turns.values()]
            snapshot = {
                "allocatable": result,
                "req_rows_available": pool.available_size(),
                "waiting": len(self.waiting_queue),
                "running": len(self.running_batch.reqs),
                "session_count": len(sessions),
                "session_turn_count": len(turn_reqs),
                "session_turns_holding_kv": sum(req.kv.holds_kv for req in turn_reqs),
            }
            if snapshot != _last_sched_snapshot[0]:
                _emit("scheduler_capacity_snapshot", **snapshot)
                _last_sched_snapshot[0] = snapshot
            return result

        TokenizerManager._dispatch_to_scheduler = dispatch
        TokenizerManager._async_dispatch_to_scheduler = async_dispatch
        TokenizerManager._send_one_request = send_one
        SchedulerRequestReceiver._pull_raw_reqs = pull
        Scheduler.get_num_allocatable_reqs = allocatable
        SessionController.open = open_session
        Session.create_req = create_req
        Session.finish_req = finish_req
        Session.abort_req = abort_req
        _emit("observer_installed")
    except Exception as exc:
        _emit("observer_install_error", error=repr(exc))
