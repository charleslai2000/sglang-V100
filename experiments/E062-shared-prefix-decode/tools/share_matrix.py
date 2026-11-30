"""Re-measure the E062 in-batch sharing matrix end to end.

Boots one server per case with `SGLANG_TL_DECODE_SHARE_STEPS` sampling enabled,
then folds the per-step page statistics in the server log into
`evidence/sharing.json` with `share_extract.py`. This is the durable version of
the throwaway shell loop used for the first run, so the whole table can be
reproduced from the repository.

    python share_matrix.py                 # every case
    python share_matrix.py --only 32k-50-g1,32k-50-g4i
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../.."))
PROBE = os.path.join(REPO, "experiments/E061-longctx-decode/tools/probe.py")
EXTRACT = os.path.join(HERE, "share_extract.py")
EVIDENCE = os.path.abspath(os.path.join(HERE, "../evidence/sharing.json"))
SERVER_PYTHON = os.environ.get(
    "E059_PYTHON", "/data/t011/repos/marlin_v100-g002/source/.venv/bin/python"
)
PYTHON = os.environ.get("E062_PYTHON", sys.executable)

CASES = [
    # label, ctx, shared fraction, independent prefixes, interleave, port
    ("32k-50-g1", 32768, 0.50, 1, False, 30710),
    ("32k-75-g1", 32768, 0.75, 1, False, 30711),
    ("16k-50-g1", 16384, 0.50, 1, False, 30712),
    ("16k-75-g1", 16384, 0.75, 1, False, 30713),
    ("32k-00-g1", 32768, 0.00, 1, False, 30714),
    ("32k-50-g4", 32768, 0.50, 4, False, 30715),
    ("32k-50-g4i", 32768, 0.50, 4, True, 30716),
]


def run_case(case, env, out):
    label, ctx, frac, groups, interleave, port = case
    probe_out = f"/var/tmp/e062_probe_{label}.json"
    server_log = f"/var/tmp/e059_srv_E061_{label}.log"
    command = [
        PYTHON,
        PROBE,
        "--label",
        label,
        "--port",
        str(port),
        "--batch",
        "32",
        "--contexts",
        str(ctx),
        "--shared-frac",
        str(frac),
        "--extra-case",
        "",
        "--prefix-groups",
        str(groups),
        "--new-tokens",
        "512",
        "--decode-tokens",
        "24",
        "--reps",
        "1",
        "--env",
        "SGLANG_TL_DECODE=1;SGLANG_TL_DECODE_SHARE_STEPS=400",
        "--out",
        probe_out,
    ]
    if interleave:
        command.append("--interleave")
    print(f"[{label}] probe", flush=True)
    subprocess.run(command, check=True, cwd=REPO, env=env)

    extract = [
        PYTHON,
        EXTRACT,
        "--log",
        server_log,
        "--label",
        label,
        "--ctx",
        str(ctx),
        "--frac",
        str(frac),
        "--groups",
        str(groups),
        "--out",
        out,
    ]
    if interleave:
        extract.append("--interleave")
    subprocess.run(extract, check=True, cwd=REPO, env=env)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    parser.add_argument("--out", default=EVIDENCE)
    args = parser.parse_args()
    only = {item for item in args.only.split(",") if item}
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", "/var/tmp/stubs:" + os.path.join(REPO, "python"))
    env["E059_PYTHON"] = SERVER_PYTHON
    env.setdefault("E059_MODEL", "/var/tmp/lfm3")
    out = os.path.abspath(args.out)
    # share_extract.py appends to an existing record list, so start from [].
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as stream:
        json.dump([], stream)
    for case in CASES:
        if only and case[0] not in only:
            continue
        run_case(case, env, out)
    with open(out) as stream:
        rows = json.load(stream)
    for row in rows:
        print(
            f"{row['label']:12s} rows={row['rows']:3d} "
            f"reuse={row['page_reuse_ratio']:.4f} "
            f"shared_tokens={row['group_shared_tokens'][:1]} "
            f"shared_frac_reads={row['shared_page_fraction_of_reads']:.4f}"
        )


if __name__ == "__main__":
    main()
