"""Import a Kineto trace into SQLite and answer the questions E064 asks of it.

    python trace_sqlite.py import evidence/trace-A-32K50.json.gz --db /var/tmp/e064.db
    python trace_sqlite.py kernels --db /var/tmp/e064.db
    python trace_sqlite.py steps   --db /var/tmp/e064.db
    python trace_sqlite.py gaps    --db /var/tmp/e064.db
    python trace_sqlite.py sync    --db /var/tmp/e064.db

Why SQLite: a 4 MB trace is ~100k events, and the interesting questions are joins
(kernel time per step window, idle inside a step, host time before a sync). The
schema keeps the raw event fields (pid/tid/ts/dur/name/cat/args) plus two derived
columns -- `stream` and `is_cuda` -- so a query never has to re-parse the JSON.
`sync` rows additionally carry the call stack (the profiler records it for CUDA
runtime calls when the window was started with with_stack=True), which is how a
GPU scalar read or a `.item()` shows up as a Python frame instead of a mystery.
"""

import argparse
import gzip
import json
import os
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    pid INTEGER, tid INTEGER, ts REAL, dur REAL,
    name TEXT, cat TEXT, args TEXT, stream INTEGER,
    kind TEXT, is_cuda INTEGER
);
CREATE TABLE IF NOT EXISTS sync (
    id INTEGER PRIMARY KEY,
    name TEXT, ts REAL, dur REAL, stream INTEGER,
    external_id INTEGER, correlation INTEGER,
    stack TEXT, top_python TEXT
);
CREATE INDEX IF NOT EXISTS events_name ON events(name);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS sync_name ON sync(name);
"""

# Kineto categories. Only these three execute on the GPU timeline; the
# `gpu_user_annotation` rows are the step windows around them and must not be
# summed with them (that mistake reported 2151 ms of "kernel" time for 40
# `scheduler.run_batch` annotations in the E063 trace).
GPU_KINDS = {"kernel", "gpu_memcpy", "gpu_memset"}
ANNOTATION_KINDS = {"gpu_user_annotation", "user_annotation"}

RUNTIME_SYNC = (
    "cudaDeviceSynchronize",
    "cudaStreamSynchronize",
    "cudaMemcpy",
    "cudaMemcpyAsync",
    "cudaHostAlloc",
    "cudaFree",
)


def load_trace(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as stream:
        return json.load(stream)


def event_rows(trace):
    """Kineto puts GPU kernels in `traceEvents` and flow/link records too."""
    rows = []
    for index, event in enumerate(trace.get("traceEvents", [])):
        if event.get("ph") not in ("X", "C"):
            continue
        args = event.get("args") or {}
        stream = args.get("stream") if isinstance(args, dict) else None
        category = event.get("cat", "")
        rows.append(
            (
                index,
                event.get("pid", 0),
                event.get("tid", 0),
                float(event.get("ts", 0.0)),
                float(event.get("dur", 0.0)),
                event.get("name", ""),
                category,
                json.dumps(args) if args else None,
                stream if isinstance(stream, int) else None,
                category or "other",
                1 if category in GPU_KINDS else 0,
            )
        )
    return rows


def stack_frames(args):
    stack = args.get("stack") if isinstance(args, dict) else None
    if not stack:
        return None, None
    frames = []
    for frame in stack:
        name = frame.get("name") or ""
        file = frame.get("file") or frame.get("filename") or ""
        line = frame.get("line") or frame.get("lineno") or ""
        frames.append(f"{file}:{line} {name}".strip())
    python = [
        frame for frame in frames
        if frame and (".py:" in frame or frame.startswith("sglang"))
    ]
    return " <- ".join(frames), (python[0] if python else None)


def build_db(path, db_path):
    trace = load_trace(path)
    if os.path.exists(db_path):
        os.remove(db_path)
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    con.executemany(
        "INSERT INTO events (id,pid,tid,ts,dur,name,cat,args,stream,kind,is_cuda) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        event_rows(trace),
    )
    sync_rows = []
    for event in trace.get("traceEvents", []):
        name = event.get("name", "")
        if not any(name.startswith(prefix) for prefix in RUNTIME_SYNC):
            continue
        args = event.get("args") or {}
        full, top = stack_frames(args)
        sync_rows.append(
            (
                None, name, float(event.get("ts", 0.0)),
                float(event.get("dur", 0.0)),
                args.get("stream") if isinstance(args.get("stream"), int) else None,
                event.get("args", {}).get("External id"),
                event.get("args", {}).get("correlation"),
                full, top,
            )
        )
    con.executemany(
        "INSERT INTO sync (id,name,ts,dur,stream,external_id,correlation,stack,"
        "top_python) VALUES (?,?,?,?,?,?,?,?,?)",
        sync_rows,
    )
    con.commit()
    return con, len(trace.get("traceEvents", [])), len(sync_rows)


def gap_rows(con, min_us=50.0):
    """Idle gaps on the GPU timeline, between consecutive kernel executions."""
    cur = con.execute(
        "SELECT ts, dur FROM events WHERE is_cuda = 1 ORDER BY ts"
    )
    previous_end = None
    gaps = []
    for ts, dur in cur.fetchall():
        if previous_end is not None and ts - previous_end > min_us:
            gaps.append((previous_end, ts - previous_end))
        end = ts + dur
        previous_end = end if previous_end is None else max(previous_end, end)
    return gaps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command",
                        choices=["import", "kernels", "steps", "windows", "gaps", "sync"])
    parser.add_argument("path", nargs="?")
    parser.add_argument("--db", default="/var/tmp/e064_trace.db")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--min-us", type=float, default=50.0)
    args = parser.parse_args()

    if args.command == "import":
        con, total, syncs = build_db(args.path, args.db)
        print(json.dumps({"db": args.db, "events": total, "sync_rows": syncs}))
        return
    if not args.path:
        con = sqlite3.connect(args.db)
    else:
        con, _, _ = build_db(args.path, args.db)

    if args.command == "kernels":
        rows = con.execute(
            "SELECT name, COUNT(*), ROUND(SUM(dur)/1000.0, 1) AS gpu_ms "
            "FROM events WHERE is_cuda = 1 GROUP BY name "
            "ORDER BY gpu_ms DESC LIMIT ?",
            (args.limit,),
        ).fetchall()
        total = con.execute(
            "SELECT ROUND(SUM(dur)/1000.0, 1) FROM events WHERE is_cuda = 1"
        ).fetchone()[0]
        print(f"# GPU kernels, total {total} ms")
        for name, count, gpu_ms in rows:
            print(f"{gpu_ms:10.1f} ms  {count:7d}  {100.0 * gpu_ms / total:5.1f}%  {name}")
    elif args.command == "steps":
        rows = con.execute(
            "SELECT name, kind, COUNT(*), ROUND(AVG(dur)/1000.0, 2), "
            "ROUND(MAX(dur)/1000.0, 2) FROM events WHERE kind IN "
            "('user_annotation','gpu_user_annotation') GROUP BY name, kind "
            "ORDER BY COUNT(*) DESC LIMIT ?",
            (args.limit,),
        ).fetchall()
        print("# step windows: user_annotation = host dispatch, "
              "gpu_user_annotation = GPU window")
        for name, kind, count, avg, high in rows:
            print(f"{count:6d}x  avg {avg:8.2f} ms  max {high:8.2f} ms  {kind:20s} {name}")
    elif args.command == "windows":
        # Per step instance: the GPU window (annotation duration) against the
        # kernels that ran inside it. This is op_budget's rule in SQL, used here
        # as an independent cross-check of the Python attribution.
        rows = con.execute(
            "SELECT ts, dur, name FROM events WHERE kind = 'gpu_user_annotation' "
            "ORDER BY ts"
        ).fetchall()
        print(f"# {len(rows)} GPU step windows")
        print(f"{'kind':22s}{'window ms':>10s}{'kernel ms':>11s}{'busy':>7s}{'kernels':>9s}")
        for ts, dur, name in rows[: args.limit]:
            kernel_ms, count = con.execute(
                "SELECT COALESCE(SUM(dur), 0), COUNT(*) FROM events "
                "WHERE is_cuda = 1 AND ts >= ? AND ts < ?",
                (ts, ts + dur),
            ).fetchone()
            print(f"{name[:22]:22s}{dur / 1000.0:10.2f}{kernel_ms / 1000.0:11.2f}"
                  f"{100.0 * kernel_ms / max(dur, 1e-9):6.0f}%{count:9d}")
    elif args.command == "gaps":
        gaps = gap_rows(con, args.min_us)
        total = sum(dur for _, dur in gaps)
        print(f"# {len(gaps)} GPU idle gaps > {args.min_us} us, total {total / 1000.0:.2f} ms")
        for start, dur in sorted(gaps, key=lambda row: -row[1])[: args.limit]:
            print(f"{dur / 1000.0:8.2f} ms  at ts={start:.1f}")
    elif args.command == "sync":
        rows = con.execute(
            "SELECT name, COUNT(*), ROUND(SUM(dur)/1000.0, 2) FROM sync "
            "GROUP BY name ORDER BY SUM(dur) DESC LIMIT ?",
            (args.limit,),
        ).fetchall()
        print("# CUDA runtime sync calls")
        for name, count, total_ms in rows:
            print(f"{total_ms:9.2f} ms  {count:6d}  {name}")
        stacks = con.execute(
            "SELECT top_python, COUNT(*), ROUND(SUM(dur)/1000.0, 2) FROM sync "
            "WHERE top_python IS NOT NULL GROUP BY top_python "
            "ORDER BY SUM(dur) DESC LIMIT ?",
            (args.limit,),
        ).fetchall()
        if stacks:
            print("\n# by innermost python frame")
            for frame, count, total_ms in stacks:
                print(f"{total_ms:9.2f} ms  {count:6d}  {frame}")


if __name__ == "__main__":
    main()
