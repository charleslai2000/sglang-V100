#!/usr/bin/env python3
"""Summarize one validated E067 P02 Nsight SQLite capture."""
from __future__ import annotations

import argparse
import collections
import json
import sqlite3
from pathlib import Path


def _union_ns(intervals):
    total = 0
    end = None
    for start, stop in sorted(intervals):
        if end is None or start > end:
            total += stop - start
        elif stop > end:
            total += stop - end
        end = max(end or stop, stop)
    return total


def _kernel_family(name):
    lower = name.lower()
    if name == "_fwd_kernel":
        return "attention_symbol_fwd_kernel"
    if "cutlass::kernel" in lower or "cublas" in lower:
        return "gemm_linear"
    if "causal_conv" in lower or "lfm3_short_conv" in lower:
        return "mamba_conv"
    if "logsumexp" in lower or "logprob" in lower or "logits" in lower:
        return "logits_logprob"
    return "other"


def analyze(profile_dir: Path):
    sqlite_path = profile_dir / "service-C1/server-profile.sqlite"
    stage = json.loads(
        (profile_dir / "service-C1/profiled-forward.json").read_text()
    )
    preflight = json.loads(
        (profile_dir / "service-C1/profile-preflight.json").read_text()
    )
    manifest = json.loads((profile_dir / "experiment.json").read_text())
    if not manifest.get("profile_only_diagnostic"):
        raise RuntimeError("input is not a profile-only run")
    expected_batch = stage["forward_batch_id"]
    with sqlite3.connect(sqlite_path) as db:
        processes = db.execute(
            "SELECT globalPid,pid,name FROM PROCESSES"
        ).fetchall()
        target_pids = {
            int(row[0]) for row in preflight.get("descendant_processes", [])
        }
        candidates = []
        for global_pid, pid, name in processes:
            if int(pid) not in target_pids:
                continue
            count = db.execute(
                "SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE globalPid=?",
                (global_pid,),
            ).fetchone()[0]
            if count:
                candidates.append((count, global_pid, pid, name))
        if not candidates:
            raise RuntimeError("no captured CUDA kernels belong to the server process tree")
        _, global_pid, pid, process_name = max(candidates)
        ranges = db.execute(
            "SELECT start,end,text,globalTid FROM NVTX_EVENTS "
            "WHERE (text LIKE 'e067.micro_extend.%' "
            "OR text LIKE 'e067.tilelang.%') "
            "AND globalTid>=? AND globalTid<?",
            (global_pid, global_pid + (1 << 24)),
        ).fetchall()
        marker = f"e067.micro_extend.batch:{expected_batch}"
        selected = [row for row in ranges if row[2] == marker and row[1] is not None]
        if len(selected) != 1:
            raise RuntimeError(f"expected one NVTX marker for {expected_batch}; got {selected}")
        range_start, range_end, _, _ = selected[0]

        name_map = dict(db.execute("SELECT id,value FROM StringIds"))
        kernel_rows = db.execute(
            "SELECT start,end,demangledName,correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "WHERE globalPid=? AND start>=? AND end<=?",
            (global_pid, range_start, range_end),
        ).fetchall()
        if not kernel_rows:
            raise RuntimeError("the marked transaction Forward has no GPU kernels")
        family = collections.defaultdict(lambda: {"count": 0, "gpu_kernel_ms": 0.0})
        names = collections.defaultdict(lambda: {"count": 0, "gpu_kernel_ms": 0.0})
        correlations = set()
        intervals = []
        for start, end, name_id, correlation_id in kernel_rows:
            name = name_map.get(name_id, str(name_id))
            elapsed_ms = (end - start) / 1e6
            key = _kernel_family(name)
            family[key]["count"] += 1
            family[key]["gpu_kernel_ms"] += elapsed_ms
            names[name]["count"] += 1
            names[name]["gpu_kernel_ms"] += elapsed_ms
            correlations.add(correlation_id)
            intervals.append((start, end))

        thread_start, thread_end = global_pid, global_pid + (1 << 24)
        runtime_rows = db.execute(
            "SELECT start,end,nameId,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME "
            "WHERE globalTid>=? AND globalTid<? AND start>=? AND end<=?",
            (thread_start, thread_end, range_start, range_end),
        ).fetchall()
        api = collections.defaultdict(lambda: {"count": 0, "host_api_ms": 0.0})
        runtime_correlations = set()
        for start, end, name_id, correlation_id in runtime_rows:
            name = name_map.get(name_id, str(name_id))
            api[name]["count"] += 1
            api[name]["host_api_ms"] += (end - start) / 1e6
            runtime_correlations.add(correlation_id)

        memcpy_kind = dict(
            (kind, label) for kind, _enum, label
            in db.execute("SELECT id,name,label FROM ENUM_CUDA_MEMCPY_OPER")
        )
        copies = collections.defaultdict(
            lambda: {"count": 0, "bytes": 0, "gpu_copy_ms": 0.0, "correlated_runtime": 0}
        )
        memcpy_rows = db.execute(
            "SELECT start,end,bytes,copyKind,correlationId FROM CUPTI_ACTIVITY_KIND_MEMCPY "
            "WHERE globalPid=? AND start>=? AND end<=?",
            (global_pid, range_start, range_end),
        ).fetchall()
        for start, end, nbytes, kind, correlation_id in memcpy_rows:
            label = memcpy_kind.get(kind, f"unknown:{kind}")
            copies[label]["count"] += 1
            copies[label]["bytes"] += nbytes or 0
            copies[label]["gpu_copy_ms"] += (end - start) / 1e6
            copies[label]["correlated_runtime"] += correlation_id in runtime_correlations

        nvtx = []
        tilelang_metadata = []
        for start, end, name, global_tid in ranges:
            if not name or end is None or not (range_start <= start and end <= range_end):
                continue
            row = {"name": name, "duration_ms": (end - start) / 1e6}
            nvtx.append(row)
            if name not in {
                "e067.tilelang.full.page_table_metadata",
                "e067.tilelang.swa.rail_metadata",
            }:
                continue

            calls = db.execute(
                "SELECT start,end,nameId,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME "
                "WHERE globalTid=? AND start>=? AND end<=?",
                (global_tid, start, end),
            ).fetchall()
            call_ids = {call[3] for call in calls}
            if call_ids:
                marks = ",".join("?" for _ in call_ids)
                correlated_kernels = db.execute(
                    "SELECT end-start FROM CUPTI_ACTIVITY_KIND_KERNEL "
                    f"WHERE globalPid=? AND correlationId IN ({marks})",
                    [global_pid, *sorted(call_ids)],
                ).fetchall()
                correlated_memcpy = db.execute(
                    "SELECT bytes,end-start FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                    f"WHERE globalPid=? AND correlationId IN ({marks})",
                    [global_pid, *sorted(call_ids)],
                ).fetchall()
            else:
                correlated_kernels = []
                correlated_memcpy = []
            tilelang_metadata.append({
                **row,
                "cuda_runtime_call_count": len(calls),
                "cuda_runtime_call_sum_ms": sum(
                    call[1] - call[0] for call in calls
                ) / 1e6,
                "correlated_kernel_count": len(correlated_kernels),
                "correlated_kernel_sum_ms": sum(
                    kernel[0] for kernel in correlated_kernels
                ) / 1e6,
                "correlated_memcpy_count": len(correlated_memcpy),
                "correlated_memcpy_bytes": sum(
                    copy[0] or 0 for copy in correlated_memcpy
                ),
            })

    profile_range_ms = (range_end - range_start) / 1e6
    gpu_kernel_ms = sum(row["gpu_kernel_ms"] for row in names.values())
    result = {
        "experiment_id": manifest["experiment_id"],
        "nsys_version": preflight["nsys_version"],
        "capture_range": "cudaProfilerApi",
        "target_process": {"pid": pid, "name": process_name},
        "forward_batch_id": expected_batch,
        "batch_size": stage["batch_size"],
        "formal_history_tokens": [
            row["formal_history_tokens"] for row in stage["members"]
        ],
        "nvtx_range_ms": profile_range_ms,
        "nvtx_subranges": nvtx,
        "tilelang_metadata_ranges": tilelang_metadata,
        "gpu_kernel_count": len(kernel_rows),
        "gpu_kernel_sum_ms": gpu_kernel_ms,
        "gpu_busy_union_ms": _union_ns(intervals) / 1e6,
        "nvtx_window_without_target_kernel_ms": (
            profile_range_ms - _union_ns(intervals) / 1e6
        ),
        "kernel_families": {
            key: value for key, value in sorted(family.items())
        },
        "top_kernel_symbols": [
            {"name": name, **value}
            for name, value in sorted(
                names.items(), key=lambda item: -item[1]["gpu_kernel_ms"]
            )[:20]
        ],
        "cuda_runtime_api_count": len(runtime_rows),
        "cuda_runtime_api_sum_ms": sum(
            row["host_api_ms"] for row in api.values()
        ),
        "cuda_runtime_apis": {
            key: value for key, value in sorted(
                api.items(), key=lambda item: -item[1]["host_api_ms"]
            )
        },
        "cuda_runtime_kernel_correlation_ids": len(correlations & runtime_correlations),
        "cuda_memcpy_count": len(memcpy_rows),
        "cuda_memcpy": {key: value for key, value in sorted(copies.items())},
        "stage_timing_ms": stage["stages_ms"],
        "stage_timing_note": "host intervals are mutually staged in Scheduler code; forward_host_enqueue contains the TPWorker call and is not pure CPU time; synchronization wait is not additive to GPU kernel time and is not assumed removable",
    }
    if result["cuda_runtime_kernel_correlation_ids"] != len(correlations):
        raise RuntimeError("not every target kernel correlation ID has a CUDA runtime record")
    if not memcpy_rows or any(
        copies[kind]["correlated_runtime"] != copies[kind]["count"]
        for kind in copies
    ):
        raise RuntimeError("CUDA memcpy records are missing correlated runtime calls")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.profile_dir)
    output = args.output or args.profile_dir / "nsys-analysis.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "output": str(output),
        "forward_batch_id": result["forward_batch_id"],
        "batch_size": result["batch_size"],
        "gpu_kernel_sum_ms": result["gpu_kernel_sum_ms"],
        "gpu_busy_union_ms": result["gpu_busy_union_ms"],
        "cuda_runtime_api_sum_ms": result["cuda_runtime_api_sum_ms"],
    }, indent=2))


if __name__ == "__main__":
    main()
