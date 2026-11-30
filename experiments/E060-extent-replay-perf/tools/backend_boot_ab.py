"""End-to-end backend startup A/B on an on-disk E059-shaped WAL fixture.

The original E059 /data/t011/tmp/e059_l3 directory was deleted after E059.
This tool therefore creates a new sparse 20 GiB Extent file and writes a
32.4 MB deterministic WAL with the same 86.5k-frame mix used by bench_replay.
It must not be described as the original E059 Manifest/WAL.
"""
import argparse
import cProfile
import json
import os
import pstats
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
TOOLS = os.path.dirname(__file__)
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(REPO, "python"))

import bench_replay
import legacy_extent_metadata as legacy
from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig
from sglang.srt.mem_cache.storage.extent import extent_file_backend as backend_module
from sglang.srt.mem_cache.storage.extent import extent_metadata as metadata


def config(directory, identity=None):
    identity = identity or {}
    return HiCacheStorageConfig(
        tp_rank=0, tp_size=1, pp_rank=0, pp_size=1,
        attn_cp_rank=0, attn_cp_size=1,
        is_mla_model=False, enable_storage_metrics=False,
        is_page_first_layout=identity.get("page_first", True),
        model_name=identity.get("model_name", "e060-replay-fixture"),
        kv_pool_dtypes=identity.get("kv_pool_dtypes"),
        kv_page_size=identity.get("kv_page_size"),
        model_revision=identity.get("model_revision"),
        extra_config={
            "storage_dir": directory,
            "extent_size": "64M",
            "file_size": "20G",
        },
    )


MARKER = "e060-fixture.json"


def prepare(directory, batches, identity=None):
    # Only reuse-and-reset a directory this tool created; never delete an
    # arbitrary path handed in by mistake.
    if os.path.isdir(directory) and os.listdir(directory):
        if not os.path.exists(os.path.join(directory, MARKER)):
            raise SystemExit(
                f"refusing to clear {directory}: missing {MARKER} fixture marker"
            )
        for name in os.listdir(directory):
            path = os.path.join(directory, name)
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.unlink(path)
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, MARKER), "w") as marker:
        json.dump({"tool": "E060 backend_boot_ab", "batches": batches}, marker)
    backend = backend_module.ExtentFileBackend(config(directory, identity))
    suffix = backend.config_suffix
    backend.close()
    frames = bench_replay.build_frames(batches=batches)
    generation = metadata.read_current(metadata.current_path(directory, suffix))
    wal_path = metadata.segment_path(directory, suffix, generation)
    encoded = b"".join(
        metadata.encode_frame(frame_type, seq, payload)
        for frame_type, seq, payload in frames
    )
    with open(wal_path, "ab", buffering=0) as stream:
        stream.write(encoded)
        os.fdatasync(stream.fileno())
    # Restore on every A/B leg; startup mutates namespace epoch in the manifest.
    meta_files = [
        metadata.manifest_path(directory, suffix),
        metadata.current_path(directory, suffix),
        wal_path,
    ]
    backup = tempfile.mkdtemp(prefix="e060-meta-")
    for path in meta_files:
        shutil.copy2(path, os.path.join(backup, os.path.basename(path)))
    return frames, len(encoded), generation, backup, meta_files, suffix


def restore_metadata(backup, meta_files):
    for path in meta_files:
        shutil.copy2(os.path.join(backup, os.path.basename(path)), path)


def legacy_replay(records, checkpoint_state=None, *, num_slots=None):
    tuples = [
        (frame.frame_type, frame.seq, frame.payload)
        for segment in records
        for frame in segment
    ]
    old = legacy.replay_records(tuples, checkpoint_state, num_slots=num_slots)
    # The old backend discovered this in _open_active_wal by scanning the active
    # segment. The legacy boot leg disables recovered-frame reuse, so leave this
    # unset sentinel for that original scan rather than decoding the full WAL a
    # third time here.
    return SimpleNamespace(**vars(old), max_batch_id=0)


def boot_once(implementation, profile_path=None):
    original_replay = backend_module.replay_records
    original_iter = backend_module.iter_segment_frames
    original_startup = backend_module.ExtentFileBackend._startup_metadata
    original_open = backend_module.ExtentFileBackend._open_active_wal
    if implementation == "current-quadratic-parser":
        # Isolate the parser fix: current replay and recovery-frame reuse, but
        # the pre-E060 iter_segment_frames that copied the remaining WAL tail
        # per frame. Unprofiled, so it is directly comparable to "current".
        def legacy_parser(*args, **kwargs):
            frames = legacy.iter_segment_frames(*args, **kwargs)
            tail = frames.torn_tail
            return metadata.SegmentFrames(
                [
                    metadata.WalFrame(
                        frame.frame_type,
                        frame.seq,
                        frame.payload,
                        frame.offset,
                        frame.consumed,
                    )
                    for frame in frames
                ],
                None
                if tail is None
                else metadata.TornTail(
                    tail.last_valid_offset, tail.offset, tail.reason
                ),
            )

        backend_module.replay_records = metadata.replay_records
        backend_module.iter_segment_frames = legacy_parser
    elif implementation == "current-no-reuse":
        def startup_without_reuse(instance):
            original_startup(instance)
            for name in (
                "_wal_recovered_active_generation",
                "_wal_recovered_active_frames",
                "_wal_recovered_max_batch_id",
            ):
                if hasattr(instance, name):
                    delattr(instance, name)

        backend_module.ExtentFileBackend._startup_metadata = startup_without_reuse
    elif implementation == "legacy":
        backend_module.replay_records = legacy_replay
        backend_module.iter_segment_frames = legacy.iter_segment_frames

        def startup_without_reuse(instance):
            # Keep the pre-E060 double read/parse cost: its recovery replay and
            # _open_active_wal each decoded the active WAL independently.
            original_startup(instance)
            for name in (
                "_wal_recovered_active_generation",
                "_wal_recovered_active_frames",
                "_wal_recovered_max_batch_id",
            ):
                if hasattr(instance, name):
                    delattr(instance, name)

        def open_without_frame_reuse(instance):
            # Reproduce the previous active-WAL scan, including max batch id.
            # This avoids the compatibility shim's sentinel value from
            # resetting the ID allocator to batch 1.
            for name in (
                "_wal_recovered_active_generation",
                "_wal_recovered_active_frames",
                "_wal_recovered_max_batch_id",
            ):
                if hasattr(instance, name):
                    delattr(instance, name)
            original_open(instance)

        backend_module.ExtentFileBackend._startup_metadata = startup_without_reuse
        backend_module.ExtentFileBackend._open_active_wal = open_without_frame_reuse
    else:
        backend_module.replay_records = metadata.replay_records
        backend_module.iter_segment_frames = metadata.iter_segment_frames
    profiler = cProfile.Profile() if profile_path else None
    started = time.perf_counter()
    try:
        if profiler:
            profiler.enable()
        instance = backend_module.ExtentFileBackend(config(BOOT_DIR))
        if profiler:
            profiler.disable()
        elapsed = time.perf_counter() - started
        stats = {
            "entries": len(instance._allocator._index),
            "next_batch_id": instance._next_batch_id,
            "wal_generation": instance._wal_generation,
        }
        instance._constructor_complete = False
        instance.close()  # leave the replay WAL intact for the A/B restore
        if profiler:
            profiler.dump_stats(profile_path)
            with open(profile_path + ".txt", "w") as output:
                pstats.Stats(profiler, stream=output).sort_stats("tottime").print_stats(30)
        return {"implementation": implementation, "startup_s": elapsed, **stats}
    finally:
        backend_module.replay_records = original_replay
        backend_module.iter_segment_frames = original_iter
        backend_module.ExtentFileBackend._startup_metadata = original_startup
        backend_module.ExtentFileBackend._open_active_wal = original_open


BOOT_DIR = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="/data/t011/tmp/e060-backend-ab")
    parser.add_argument("--batches", type=int, default=7500)
    parser.add_argument("--out", default=os.path.join(os.path.dirname(TOOLS), "evidence/backend_boot_ab.json"))
    parser.add_argument("--legacy-only", action="store_true")
    parser.add_argument("--current-only", action="store_true")
    parser.add_argument(
        "--profile",
        action="store_true",
        help="also profile the current boot; the profiled leg is not timed",
    )
    parser.add_argument(
        "--measure-reuse",
        action="store_true",
        help="also time the indexed replay with active-WAL frame reuse disabled",
    )
    parser.add_argument(
        "--measure-parser",
        action="store_true",
        help="also time the indexed replay with the pre-E060 WAL parser",
    )
    args = parser.parse_args()
    global BOOT_DIR
    BOOT_DIR = os.path.abspath(args.dir)
    frames, wal_bytes, generation, backup, meta_files, suffix = prepare(
        BOOT_DIR, args.batches
    )
    data_path = os.path.join(BOOT_DIR, f"hicache.data{suffix}")
    result = {
        "fixture": "new on-disk WAL fixture shaped like E059; not the deleted original store",
        "data_file_size_bytes": os.stat(data_path).st_size
        if os.path.exists(data_path) else None,
        "data_file_allocated_bytes": os.stat(data_path).st_blocks * 512
        if os.path.exists(data_path) else None,
        "wal_bytes": wal_bytes,
        "wal_frames": len(frames),
        "wal_generation": generation,
        "legs": [],
    }
    try:
        implementations = (
            ["legacy"]
            if args.legacy_only
            else ["current"]
            if args.current_only
            else ["legacy", "current"]
        )
        if args.measure_reuse:
            implementations.append("current-no-reuse")
        if args.measure_parser:
            implementations.append("current-quadratic-parser")
        for implementation in implementations:
            restore_metadata(backup, meta_files)
            leg = boot_once(implementation)
            result["legs"].append(leg)
            print(json.dumps(leg), flush=True)
        if args.profile:
            # Profiled after the timed legs: cProfile overhead must not enter
            # the reported startup_s values.
            restore_metadata(backup, meta_files)
            boot_once(
                "current",
                os.path.join(os.path.dirname(args.out), "backend_current.prof"),
            )
    finally:
        shutil.rmtree(backup, ignore_errors=True)
    with open(args.out, "w") as output:
        json.dump(result, output, indent=2)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
