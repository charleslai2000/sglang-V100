"""Render the E060 evidence files as the report tables."""
import json
import os

TOOLS = os.path.dirname(__file__)
EVIDENCE = os.path.join(os.path.dirname(TOOLS), "evidence")


def load(name):
    path = os.path.join(EVIDENCE, name)
    if not os.path.exists(path):
        return None
    with open(path) as stream:
        return json.load(stream)


def main():
    print("## WAL replay (in-memory, `bench_replay.py`)\n")
    print("| batches | frames | WAL MiB | legacy s | current s | speedup | digest |")
    print("|---|---|---|---|---|---|---|")
    for name in ("synthetic_2mb.json", "synthetic_9mb.json", "synthetic_35mb.json"):
        data = load(name)
        if not data:
            continue
        report = data["report"]
        print(
            f"| {report['batches']} | {report['frames']} | {report['wal_mb']} | "
            f"{report['legacy_s']} | {report['current_s']} | "
            f"{report['legacy_s'] / report['current_s']:.1f}x | "
            f"{'identical' if report['identical'] else 'DIFFERS'} |"
        )

    print("\n## Backend startup on disk (`backend_boot_ab.py`)\n")
    print("| fixture | data file | WAL MiB | legacy s | current s | entries | speedup |")
    print("|---|---|---|---|---|---|---|")
    for name in ("backend_boot_2m.json", "backend_boot_ab_32m.json"):
        data = load(name)
        if not data:
            continue
        legs = {leg["implementation"]: leg for leg in data["legs"]}
        if "legacy" not in legs or "current" not in legs:
            continue
        legacy, current = legs["legacy"], legs["current"]
        size = data["data_file_size_bytes"] / 1e9 if data["data_file_size_bytes"] else 0
        wal = data["wal_bytes"] / 1024**2
        same = legacy["entries"] == current["entries"]
        print(
            f"| {data['wal_frames']} frames | {size:.1f} GB | {wal:.1f} | "
            f"{legacy['startup_s']:.2f} | {current['startup_s']:.2f} | "
            f"{current['entries']}{'' if same else ' (legacy differs)'} | "
            f"{legacy['startup_s'] / current['startup_s']:.1f}x |"
        )

    parser = load("backend_parser_ab_32m.json")
    if parser:
        print("\n## Parser isolation, same replay and frame reuse (`backend_parser_ab_32m.json`)\n")
        print("| implementation | startup s | entries |")
        print("|---|---|---|")
        for leg in parser["legs"]:
            print(
                f"| {leg['implementation']} | {leg['startup_s']:.2f} | "
                f"{leg['entries']} |"
            )

    print("\n## Real server startup (`server_boot_ab_paired.json`, same restored fixture)\n")
    print("| leg | ready | wall s | peak MiB | cleanup GPU MiB |")
    print("|---|---|---|---|---|")
    boot = load("server_boot_ab_paired.json")
    if boot:
        for leg in boot["legs"]:
            cleanup = leg.get("cleanup", {})
            print(
                f"| {leg['leg']} | {leg['ready_s']} s | {leg['wall_s']} | "
                f"{leg['peak_mib']} | {cleanup.get('gpu_memory_mib', 'n/a')} |"
            )

    decode = load("decode_fpm.json")
    if decode:
        step = decode["decode_step_ms"]
        print("\n## Decode step GPU span (DeviceTimer / FPM)\n")
        print(
            f"- spans={step['count']} median={step['median']:.2f} ms "
            f"p90={step['p90']:.2f} ms"
        )
        print(
            f"- warm prefix: cached={decode['prefix_warmup']['cached']} of "
            f"{decode['prefix_warmup']['prompt_tokens']} tokens"
        )
        print(
            f"- boot to ready: {decode['boot']['ready_s']} s, "
            f"peak {decode['boot']['peak_mib']} MiB"
        )

    fuzz = load("replay_diff_fuzz.json")
    if fuzz:
        report = fuzz["report"]
        print("\n## Differential fuzz (`diff_replay.py`)\n")
        print(
            f"- cases={report['cases']} batches={report['batches']} "
            f"slots={report['slots']} seed={report['seed']} "
            f"mismatches={report['mismatches']}"
        )
        print(f"- coverage: {json.dumps(report['coverage'])}")


if __name__ == "__main__":
    main()
