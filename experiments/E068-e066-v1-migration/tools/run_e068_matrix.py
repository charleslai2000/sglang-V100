#!/usr/bin/env python3
"""Drive the E068 scenario matrix through the adapted E066 SDK harness."""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

FAILURE_POINTS = (
    "prepare",
    "forward",
    "score_readout",
    "append_commit",
    "probe_discard",
    "decode_resume",
)
CANCEL_PHASES = (
    "decode",
    "paused",
    "prepare",
    "forward_in_flight",
    "readout",
    "commit",
    "discard",
    "resume",
)


def health(base):
    try:
        with urllib.request.urlopen(base.rsplit("/v1", 1)[0] + "/health", timeout=5) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:31700/v1")
    p.add_argument("--out-dir", default="/var/tmp/e068-matrix")
    p.add_argument("--timeout", type=float, default=300)
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    harness = Path(__file__).resolve().parent / "run_e068_sdk.py"
    py = sys.executable

    cases = [("success", []), ("stream", []), ("error", [])]
    cases += [("failure", ["--failure-point", fp]) for fp in FAILURE_POINTS]
    cases += [("cancel_phase", ["--cancel-at", cp]) for cp in CANCEL_PHASES]

    results = []
    for i, (scenario, extra) in enumerate(cases):
        name = scenario + ("-" + extra[1] if extra else "")
        output = out / f"{name}.json"
        cmd = [
            py,
            str(harness),
            "--base-url",
            args.base_url,
            "--scenario",
            scenario,
            "--minimal-prompt",
            "--max-tokens",
            "24",
            "--final-after-output-tokens",
            "24",
            "--output",
            str(output),
            *extra,
        ]
        started = time.monotonic()
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=args.timeout
        )
        elapsed = time.monotonic() - started
        payload = {}
        if output.exists():
            try:
                payload = json.loads(output.read_text())
            except json.JSONDecodeError:
                payload = {}
        record = {
            "case": name,
            "scenario": scenario,
            "extra": extra,
            "returncode": proc.returncode,
            "elapsed_s": round(elapsed, 3),
            "finish_reason": payload.get("finish_reason"),
            "n_tokens": len(payload.get("response_token_ids") or []),
            "results": payload.get("cognitive_operation_results"),
            "stderr_tail": proc.stderr[-800:],
            "healthy_after": health(args.base_url),
        }
        results.append(record)
        print(
            f"{name:32s} rc={proc.returncode} finish={record['finish_reason']} "
            f"tokens={record['n_tokens']} healthy={record['healthy_after']} "
            f"elapsed={record['elapsed_s']}s"
        )
        if proc.returncode != 0:
            print(record["stderr_tail"])
    (out / "matrix.json").write_text(json.dumps(results, indent=2))
    bad = [r for r in results if r["returncode"] != 0 or not r["healthy_after"]]
    print(f"\n{len(results) - len(bad)}/{len(results)} cases passed")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
