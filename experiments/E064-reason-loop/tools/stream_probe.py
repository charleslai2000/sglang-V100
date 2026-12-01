"""E064 diagnostic: streaming-session continuation probe.

Boots the server once and drives N streaming sessions with per-turn progress and
per-turn timeouts, so a hang is reported as `turn timeout` instead of blocking
the caller. Reports inherited KV per turn (the state-reuse evidence) and the
abort/error messages the scheduler returns.

    python stream_probe.py --sessions 8 --ctx 4096 --segments 3
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, os.path.join(HERE, "../../E059-three-tier-eval/tools"))
sys.path.insert(0, HERE)

import harness  # noqa: E402
import loop  # noqa: E402

FPM_ENDPOINT = "ipc:///tmp/e064-probe-fpm"
PY_SPY = "/data/t011/venv/sglang/bin/py-spy"


def one_session(port, ctx, segments, seg_len, rows, index,
                turn_tokens=0, lock=None):
    prefix = loop.token_stream(ctx, seed=1000 + index)
    row = {"session": index, "turns": []}
    session_id = loop.open_session(port, 4 * (ctx + 4096))
    row["session_id"] = session_id
    if session_id is None:
        rows.append({**row, "error": "open_session failed"})
        return
    try:
        for turn in range(segments):
            if turn == 0:
                ids = prefix
            elif turn_tokens:
                ids = loop.token_stream(turn_tokens, seed=500 + index * 100 + turn)
            else:
                ids = []
            if lock is not None:
                lock.acquire()
            started = time.perf_counter()
            try:
                out = loop.generate(port, ids, seg_len, session_id=session_id,
                                    timeout=180)
            except Exception as exc:  # noqa: BLE001
                row["turns"].append(
                    {"turn": turn, "error": repr(exc)[:200],
                     "elapsed_s": round(time.perf_counter() - started, 1)}
                )
                break
            if lock is not None:
                lock.release()
            row["turns"].append(
                {
                    "turn": turn,
                    "sent": len(ids),
                    "prompt": out["prompt_tokens"],
                    "cached": out["cached_tokens"],
                    "completion": out["completion_tokens"],
                    "wall_ms": out["wall_ms"],
                    "error": out["error"],
                }
            )
            if out["error"]:
                break
    finally:
        loop.close_session(port, session_id)
    rows.append(row)


def dump_stacks(pid, label):
    """py-spy the server and its children: a hang must report where it sits."""
    pids = [pid]
    try:
        children = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True,
                                  text=True).stdout.split()
        pids.extend(int(child) for child in children)
    except Exception:  # noqa: BLE001
        pass
    out = {}
    for target in pids:
        try:
            result = subprocess.run(
                ["sudo", "-n", PY_SPY, "dump", "--pid", str(target)],
                capture_output=True, text=True, timeout=120,
            )
            out[str(target)] = (result.stdout or result.stderr)[-6000:]
        except Exception as exc:  # noqa: BLE001
            out[str(target)] = f"dump failed: {exc!r}"
    path = f"/var/tmp/e064_stacks_{label}_{int(time.time())}.txt"
    with open(path, "w") as stream:
        for target, text in out.items():
            stream.write(f"=========== pid={target}\n{text}\n")
    print(json.dumps({"stacks": path}), flush=True)
    return path


def scenario(port, sessions, ctx, segments, seg_len=48, turn_tokens=0,
             sequential=False):
    rows = []
    lock = threading.Lock() if sequential else None
    threads = [
        threading.Thread(target=one_session,
                        args=(port, ctx, segments, seg_len, rows, i,
                              turn_tokens, lock))
        for i in range(sessions)
    ]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return {
        "sessions": sessions,
        "ctx": ctx,
        "segments": segments,
        "wall_s": round(time.perf_counter() - started, 1),
        "rows": sorted(rows, key=lambda r: r["session"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=30910)
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--segments", type=int, default=3)
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--sweep", default="",
                        help="comma separated session counts to sweep")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--turn-tokens", type=int, default=0,
                        help="tokens sent on continuation turns (0 = append-only)")
    parser.add_argument("--sequential", action="store_true",
                        help="serialize turns across sessions")
    parser.add_argument("--dump-after", type=float, default=0.0,
                        help="py-spy dump server stacks this many seconds in")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    boot = harness.boot(
        "E064_streamprobe", args.port, "L1",
        extra_args=[
            "--enable-streaming-session",
            "--enable-forward-pass-metrics",
            "--forward-pass-metrics-ipc-name", FPM_ENDPOINT,
        ],
        env_extra={"SGLANG_TL_DECODE": "1", "SGLANG_TL_SHARED_DECODE": "1"},
    )
    print(json.dumps({"boot_ok": boot["ok"], "pid": boot.get("pid")}), flush=True)
    results = []
    try:
        if not boot["ok"]:
            raise SystemExit("boot failed")
        harness.flush(args.port)
        timer = None
        if args.dump_after > 0:
            timer = threading.Timer(
                args.dump_after, dump_stacks, args=(boot["pid"], "probe")
            )
            timer.daemon = True
            timer.start()
        counts = [int(x) for x in args.sweep.split(",") if x.strip()] or [args.sessions]
        for count in counts:
            harness.flush(args.port)
            result = scenario(args.port, count, args.ctx, args.segments,
                              turn_tokens=args.turn_tokens,
                              sequential=args.sequential)
            ok = sum(1 for row in result["rows"] if not row.get("error")
                     and all(not turn.get("error") for turn in row["turns"])
                     and len(row["turns"]) == args.segments)
            result["sessions_ok"] = ok
            results.append(result)
            print(json.dumps({"sessions": count, "ok": ok,
                              "wall_s": result["wall_s"]}), flush=True)
    finally:
        if timer is not None:
            timer.cancel()
        if not args.keep:
            print(json.dumps({"cleanup": harness.stop(args.port, root_pid=boot.get("pid"))}))
    if args.out:
        with open(args.out, "w") as stream:
            json.dump(results, stream, indent=1)


if __name__ == "__main__":
    main()
