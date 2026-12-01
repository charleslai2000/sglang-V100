"""Summarise the SGLANG_E064C_TRACE_CACHE=1 insert/match lines by request.

Usage: cache_trace.py <server log> [--csv out.csv]

The interesting rows are the ones that end up with a short device match while
their insert reported a long prefix: that is a request whose private suffix was
cached and then lost (or clamped) on the match side.
"""

import re
import sys
from collections import defaultdict

INS = re.compile(
    r"E064C insert rid=(?P<rid>\S+) tok=(?P<tok>\d+) eff=(?P<eff>\d+) "
    r"page_aligned=(?P<page_aligned>\d+) prev=(?P<prev>\d+) clamps=(?P<clamps>\{.*?\}) "
    r"-> prefix=(?P<prefix>\d+) last_dev=(?P<last_dev>\S+) swa_branch=(?P<swa_branch>\S+)"
)
MAT = re.compile(
    r"E064C match rid=(?P<rid>\S+) key=(?P<key>\d+) dev=(?P<dev>\d+) full=(?P<full>\d+) "
    r"host=(?P<host>\d+) swa_host=(?P<swa_host>\d+) swa_branch=(?P<swa_branch>\S+) "
    r"mamba_branch=(?P<mamba_branch>\S+) best=(?P<best>\S+) visited=(?P<visited>\S+)"
)


def main() -> int:
    path = sys.argv[1]
    rows = defaultdict(lambda: {"ins": [], "mat": []})
    with open(path, errors="replace") as fh:
        for line in fh:
            if "E064C insert" in line:
                m = INS.search(line)
                if m:
                    rows[m["rid"]]["ins"].append(m.groupdict())
            elif "E064C match" in line:
                m = MAT.search(line)
                if m:
                    rows[m["rid"]]["mat"].append(m.groupdict())

    print(
        "| rid | inserts | tok | eff | page_aligned | clamp | matches | "
        "key | dev | full | host | swa_branch | mamba_branch |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rid, r in rows.items():
        ins = r["ins"][-1] if r["ins"] else None
        mat = r["mat"][-1] if r["mat"] else None
        clamps = ins["clamps"] if ins else ""
        nonnull = ",".join(
            f"{k}={v}" for k, v in eval(clamps).items() if v is not None
        ) if clamps else ""
        print(
            f"| {rid} | {len(r['ins'])} | {ins['tok'] if ins else ''} | "
            f"{ins['eff'] if ins else ''} | {ins['page_aligned'] if ins else ''} | "
            f"{nonnull} | {len(r['mat'])} | {mat['key'] if mat else ''} | "
            f"{mat['dev'] if mat else ''} | {mat['full'] if mat else ''} | "
            f"{mat['host'] if mat else ''} | {mat['swa_branch'] if mat else ''} | "
            f"{mat['mamba_branch'] if mat else ''} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
