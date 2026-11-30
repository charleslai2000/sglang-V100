"""End-to-end server boot A/B on a 20 GiB Extent store with a 32 MB WAL.

The store is the on-disk fixture built by ``backend_boot_ab.prepare``: a sparse
20 GB data file plus a 32.4 MB WAL with the E059 frame mix.  The original E059
``/data/t011/tmp/e059_l3`` directory was deleted, so this is a rebuilt fixture
with the same shape, not the original store.

Each leg starts from the same restored metadata, boots the real
``sglang.launch_server`` (E059 FP16 + TileLang configuration, L3 = Extent on the
fixture) and waits for ``/health_generate``.  The legacy leg runs the same code
with ``legacy_replay_patch`` substituting the pre-E060 ``replay_records``, so the
only difference is the replay algorithm.
"""
import argparse
import json
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
TOOLS = os.path.dirname(__file__)
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(REPO, "experiments/E059-three-tier-eval/tools"))
sys.path.insert(0, os.path.join(REPO, "python"))

import backend_boot_ab as fixture  # noqa: E402
import harness  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="/data/t011/tmp/e060-server-ab")
    parser.add_argument("--batches", type=int, default=7500)
    parser.add_argument("--port", type=int, default=30580)
    parser.add_argument("--host-fraction", default="0.6")
    parser.add_argument("--legs", default="current,legacy")
    parser.add_argument("--deadline", type=float, default=3600)
    parser.add_argument(
        "--out",
        default=os.path.join(
            os.path.dirname(TOOLS), "evidence/server_boot_ab_paired.json"
        ),
    )
    args = parser.parse_args()

    # Match the actual E059 LFM3 storage identity printed by the server log:
    # ``_-var-tmp-lfm3_0_1_kvfull-float16-swa-float16-sunit-v1_..._pg256_pl``.
    # The local model resolves to this stable checkpoint-identity token, as
    # verified in the actual E059 backend startup log.
    identity = {
        "model_name": "/var/tmp/lfm3",
        "kv_pool_dtypes": "full-float16-swa-float16-sunit-v1",
        "kv_page_size": 256,
        "model_revision": "shac8a83abb4",
        "page_first": False,
    }
    frames, wal_bytes, generation, backup, meta_files, suffix = fixture.prepare(
        os.path.abspath(args.dir), args.batches, identity=identity
    )
    # The harness freezes tier flags at import time; point the L3 arguments at
    # this fixture explicitly as well as setting the server environment.
    l3_args = list(harness.TIERS["L3"])
    for index, value in enumerate(l3_args[:-1]):
        if value == "--hicache-host-memory-fraction":
            l3_args[index + 1] = args.host_fraction
        elif value == "--hicache-storage-backend-extra-config":
            storage = json.loads(l3_args[index + 1])
            storage["storage_dir"] = os.path.abspath(args.dir)
            storage["file_size"] = "20G"
            l3_args[index + 1] = json.dumps(storage)
    harness.TIERS["L3"] = l3_args
    env_base = {
        "E059_L3_DIR": os.path.abspath(args.dir),
        "E059_L3_FILE": "20G",
        "E059_HOST_FRACTION": args.host_fraction,
        "PYTHONPATH": os.pathsep.join(
            [os.path.join(REPO, "python"), TOOLS, "/var/tmp/stubs"]
        ),
    }
    current_only = ["-m", "sglang.launch_server"]
    legacy_only = ["-m", "legacy_replay_patch"]
    result = {
        "fixture": "rebuilt E059-shaped store; the original E059 store was deleted",
        "wal_bytes": wal_bytes,
        "wal_frames": len(frames),
        "host_fraction": args.host_fraction,
        "legs": [],
    }
    try:
        for leg in [name for name in args.legs.split(",") if name]:
            fixture.restore_metadata(backup, meta_files)
            started = time.perf_counter()
            boot = harness.boot(
                f"E060_boot_{leg}",
                args.port,
                "L3",
                entry=legacy_only if leg == "legacy" else current_only,
                env_extra=env_base,
                deadline=args.deadline,
                startup_grace_s=90 if leg == "legacy" else 0,
            )
            entry = {
                "leg": leg,
                "ok": boot["ok"],
                "ready_s": boot["ready_s"],
                "peak_mib": boot["peak_mib"],
                "wall_s": round(time.perf_counter() - started, 1),
                "log": boot["log"],
            }
            result["legs"].append(entry)
            print(json.dumps(entry), flush=True)
            cleanup = harness.stop(
                args.port,
                wait=180,
                root_pid=boot["pid"],
                gpu_baseline_mib=boot["gpu_baseline_mib"],
            )
            entry["cleanup"] = cleanup
            print(json.dumps({"leg": leg, "cleanup": cleanup}), flush=True)
    finally:
        import shutil

        shutil.rmtree(backup, ignore_errors=True)
    with open(args.out, "w") as output:
        json.dump(result, output, indent=2)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
