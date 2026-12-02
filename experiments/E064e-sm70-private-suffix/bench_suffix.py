"""Production-kernel screening for private suffix decode configurations."""
import argparse
import json
import os
import sys
import time

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "python"))

from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged_decode import (  # noqa: E402
    _decode_combine_kernel,
    _decode_partial_kernel,
    _min_tokens_per_split,
)


def time_cuda(fn, iterations):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iterations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--suffix", type=int, choices=(8192, 16384), required=True)
    parser.add_argument("--shared", type=int, choices=(8192, 16384, 24576), default=16384)
    parser.add_argument("--suffix-ratio", type=float, default=1.0)
    parser.add_argument("--splits", default="1,2,4,8")
    parser.add_argument("--configs", default="32:256,16:64,16:128")
    parser.add_argument("--block-n", type=int, choices=(32,64,128), default=64)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    assert torch.cuda.get_device_capability() == (7, 0), "E064-E targets SM70"
    rows, heads, heads_kv, dim, page = args.batch, 16, 4, 128, 256
    suffix_pages = args.suffix // page
    prefix_pages = args.shared // page
    width = prefix_pages + suffix_pages
    num_pages = prefix_pages + rows * suffix_pages + 16
    dtype = torch.float16
    k = torch.randn(num_pages, page, heads_kv, dim, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    q = torch.randn(rows, heads, dim, device="cuda", dtype=dtype)
    table = torch.empty(rows, width, device="cuda", dtype=torch.int32)
    shared_ids = torch.arange(prefix_pages, device="cuda", dtype=torch.int32)
    for r in range(rows):
        table[r, :prefix_pages] = shared_ids
        start = prefix_pages + r * suffix_pages
        table[r, prefix_pages:] = torch.arange(start, start + suffix_pages, device="cuda", dtype=torch.int32)
    seq = torch.full((rows,), args.suffix, device="cuda", dtype=torch.int32)
    start_tokens = torch.full((rows,), args.shared, device="cuda", dtype=torch.int32)
    suffix_seq = torch.full(
        (rows,), max(1, int(args.suffix * args.suffix_ratio)),
        device="cuda", dtype=torch.int32
    )
    # Kernel context is local suffix length, and KvStart positions it after shared prefix.
    scale = 1.0 / (dim**0.5)
    lut = torch.empty(256, dtype=dtype, device="cuda")
    results = []
    configs = [tuple(map(int, c.split(":"))) for c in args.configs.split(",")]
    for splits in map(int, args.splits.split(",")):
        for block_m, threads in configs:
            partial = _decode_partial_kernel(
                rows, heads, heads_kv, dim, page, width, num_pages, splits,
                block_m, args.block_n, threads, False, False, _min_tokens_per_split()
            )
            combine = _decode_combine_kernel(
                rows, heads, dim, splits, 128, _min_tokens_per_split()
            )
            po, pl = partial(q, k, v, lut, table, suffix_seq, start_tokens, scale, 1.0, 1.0)
            ms = time_cuda(lambda: partial(q,k,v,lut,table,suffix_seq,start_tokens,scale,1.0,1.0), args.iters)
            merge_ms = time_cuda(lambda: combine(po, pl, suffix_seq), args.iters)
            results.append({"suffix":args.suffix,"shared":args.shared,"splits":splits,"block_m":block_m,"threads":threads,"block_n":args.block_n,"partial_ms":round(ms,5),"merge_ms":round(merge_ms,5)})
            print(json.dumps(results[-1]), flush=True)
    record = {"batch":rows,"heads":heads,"heads_kv":heads_kv,"dim":dim,"page":page,"results":results}
    if args.out:
        with open(args.out,"w") as f: json.dump(record,f,indent=2)


if __name__ == "__main__":
    main()
