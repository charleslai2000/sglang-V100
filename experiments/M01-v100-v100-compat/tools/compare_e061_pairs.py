#!/usr/bin/env python3
"""Compare two matched E061 service runs (TileLang vs native).

Reports completion throughput, full-batch decode GPU spans from Forward Pass
Metrics, greedy-ID divergence points, and matched-position logprob deltas.
"""
import argparse
import json
import statistics


def load(path, batch=32):
    record = json.load(open(path))
    case = record["cases"]["decode"]
    spans = [
        span for span in case["phase_spans"]
        if span.get("decode_reqs") == batch
        and span.get("prefill_reqs") == 0
        and span.get("gpu_ms") is not None
    ]
    return record, case, spans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tilelang", required=True)
    parser.add_argument("--native", required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    tl_record, tl_case, tl_spans = load(args.tilelang, args.batch)
    nt_record, nt_case, nt_spans = load(args.native, args.batch)
    result = {
        "tilelang": {
            "label": tl_record["label"],
            "file": args.tilelang,
            "tokens_per_s": tl_case["tokens_per_s"],
            "ledger": {
                key: tl_case["ledger"][key]
                for key in (
                    "cached_tokens",
                    "prompt_tokens",
                    "new_prefill_tokens",
                    "history_recompute_tokens",
                    "generated_tokens",
                )
            },
            "full_batch_steps": len(tl_spans),
            "mean_full_batch_gpu_ms": statistics.mean(
                span["gpu_ms"] for span in tl_spans
            ),
        },
        "native": {
            "label": nt_record["label"],
            "file": args.native,
            "tokens_per_s": nt_case["tokens_per_s"],
            "ledger": {
                key: nt_case["ledger"][key]
                for key in (
                    "cached_tokens",
                    "prompt_tokens",
                    "new_prefill_tokens",
                    "history_recompute_tokens",
                    "generated_tokens",
                )
            },
            "full_batch_steps": len(nt_spans),
            "mean_full_batch_gpu_ms": statistics.mean(
                span["gpu_ms"] for span in nt_spans
            ),
        },
    }
    result["service_speedup"] = (
        result["tilelang"]["tokens_per_s"] / result["native"]["tokens_per_s"]
    )
    result["per_step_speedup"] = (
        result["native"]["mean_full_batch_gpu_ms"]
        / result["tilelang"]["mean_full_batch_gpu_ms"]
    )

    rows_tl = tl_case["rows"]
    rows_nt = nt_case["rows"]
    divergences = []
    matched = []
    for index, (tl_row, nt_row) in enumerate(zip(rows_tl, rows_nt)):
        tl_ids = tl_row["output_ids"]
        nt_ids = nt_row["output_ids"]
        first = next(
            (pos for pos in range(min(len(tl_ids), len(nt_ids))) if tl_ids[pos] != nt_ids[pos]),
            None,
        )
        if first is not None:
            divergences.append(
                {
                    "row": index,
                    "first_diff_offset": first,
                    "tilelang_token": tl_ids[first],
                    "native_token": nt_ids[first],
                }
            )
        limit = first if first is not None else min(len(tl_ids), len(nt_ids))
        tl_lp = tl_row.get("token_logprobs") or []
        nt_lp = nt_row.get("token_logprobs") or []
        for pos in range(min(limit, len(tl_lp), len(nt_lp))):
            if tl_lp[pos] is not None and nt_lp[pos] is not None:
                matched.append(abs(tl_lp[pos] - nt_lp[pos]))
    result["divergences"] = divergences
    result["divergent_rows"] = len(divergences)
    result["matched_positions"] = len(matched)
    result["mean_abs_logprob_delta"] = (
        statistics.mean(matched) if matched else None
    )
    result["max_abs_logprob_delta"] = max(matched) if matched else None

    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w") as stream:
            stream.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
