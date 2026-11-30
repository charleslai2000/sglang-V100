"""A/B instrumentation: run the launch server with the pre-E060 WAL replay.

This module is never imported by SGLang.  ``server_boot_ab.py`` launches the
server as ``python -c "import legacy_replay_patch" --port ...`` to measure how
long the same on-disk store takes to boot when
``extent_file_backend.replay_records`` is the pre-E060 implementation.  The
legacy replay result is adapted to the current ``ReplayResult`` contract
(``max_batch_id``) so only the replay algorithm differs.
"""
import runpy
import sys
from types import SimpleNamespace

import legacy_extent_metadata as legacy
from sglang.srt.mem_cache.storage.extent import extent_file_backend as backend
from sglang.srt.mem_cache.storage.extent import extent_metadata as metadata


def replay_records(records, checkpoint_state=None, *, num_slots=None):
    frames = [
        (frame.frame_type, frame.seq, frame.payload)
        for segment in records
        for frame in segment
    ]
    result = legacy.replay_records(frames, checkpoint_state, num_slots=num_slots)
    # The pre-E060 backend discovers max_batch_id in _open_active_wal, which
    # reparses the active segment; do not precompute it in this compatibility
    # adapter, or the comparison would add an extra full WAL pass.
    return SimpleNamespace(**vars(result), max_batch_id=0)


backend.replay_records = replay_records
backend.iter_segment_frames = legacy.iter_segment_frames
original_startup_metadata = backend.ExtentFileBackend._startup_metadata


def _startup_without_frame_reuse(instance):
    original_startup_metadata(instance)
    for name in (
        "_wal_recovered_active_generation",
        "_wal_recovered_active_frames",
        "_wal_recovered_max_batch_id",
    ):
        if hasattr(instance, name):
            delattr(instance, name)


backend.ExtentFileBackend._startup_metadata = _startup_without_frame_reuse
original_open_active_wal = backend.ExtentFileBackend._open_active_wal


def _open_active_wal_without_reuse(instance):
    for name in (
        "_wal_recovered_active_generation",
        "_wal_recovered_active_frames",
        "_wal_recovered_max_batch_id",
    ):
        if hasattr(instance, name):
            delattr(instance, name)
    original_open_active_wal(instance)


backend.ExtentFileBackend._open_active_wal = _open_active_wal_without_reuse

if __name__ == "__main__":  # pragma: no cover - process entry point
    sys.argv = ["sglang.launch_server"] + sys.argv[1:]
    runpy.run_module("sglang.launch_server", run_name="__main__")
