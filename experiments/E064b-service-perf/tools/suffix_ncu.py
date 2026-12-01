"""E064-B: NCU driver for the private-suffix decode attention kernel.

This is the kernel E062/E063 measured at 32.7% of the decode kernel time: the
TileLang grouped split-KV decoder over each request's *private* pages (the
shared-prefix part has its own kernel). NCU is driven here so the next SM70
optimization round has hardware utilization numbers instead of inference from
wall time: SM throughput, tensor-pipe activity, DRAM/L2 throughput, occupancy
limits and the achieved warp issue rate.

    sudo -n ncu --target-processes all --launch-skip 2 --launch-count 1 \
        --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
l1tex__throughput.avg.pct_of_peak_sustained_elapsed,\
lts__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
smsp__inst_executed.avg.per_cycle_active,\
launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem,\
launch__occupancy_limit_warps,launch__registers_per_thread,\
launch__waves_per_multiprocessor \
        /data/t011/venv/sglang/bin/python \
        experiments/E064b-service-perf/tools/suffix_ncu.py --batch 32 --ctx 32768

    # compute-limited vs memory-limited: every row reads one page twice
    ... suffix_ncu.py --batch 32 --ctx 32768 --repeat-page

Original E062 driver (same shapes, same kernel):


NCU needs a plain process to attach to, so this builds the same synthetic
page-first KV the E061 kernel benchmark uses and launches the kernel a few
times. Combine `--repeat-page` (all rows read one page) with NCU to separate
the compute-limited path from the DRAM-limited one.

    sudo -n ncu --target-processes all --launch-skip 2 --launch-count 1 \
        --metrics ... python ncu_kernel.py --batch 32 --ctx 32768
"""
import argparse
import os
import sys

import torch

REPO = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
)
sys.path.insert(0, os.path.join(REPO, "python"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--page-size", type=int, default=256)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--heads-kv", type=int, default=4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--block-m", type=int, default=32)
    parser.add_argument("--threads", type=int, default=256)
    parser.add_argument("--launches", type=int, default=4)
    parser.add_argument("--repeat-page", action="store_true")
    parser.add_argument("--kernel", default="partial", choices=["partial", "combine"])
    args = parser.parse_args()

    from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged_decode import (
        get_paged_decode_kernels,
    )

    page = args.page_size
    module = args.batch * args.ctx
    num_pages = module // page + 8
    device = "cuda"
    k4 = torch.randn(num_pages, page, args.heads_kv, args.dim, dtype=torch.float16, device=device)
    v4 = torch.randn(num_pages, page, args.heads_kv, args.dim, dtype=torch.float16, device=device)
    pages_per_row = args.ctx // page
    table = torch.zeros(args.batch, pages_per_row, dtype=torch.int32, device=device)
    if not args.repeat_page:
        for row in range(args.batch):
            table[row] = torch.arange(
                row * pages_per_row,
                (row + 1) * pages_per_row,
                dtype=torch.int32,
                device=device,
            )
    seq = torch.full((args.batch,), args.ctx, dtype=torch.int32, device=device)
    q = torch.randn(args.batch, args.heads, args.dim, dtype=torch.float16, device=device)
    lut = torch.empty(256, dtype=torch.float16, device=device)
    scale = 1.0 / (args.dim**0.5)

    partial, combine, _max_splits = get_paged_decode_kernels(
        batch=args.batch,
        heads=args.heads,
        heads_kv=args.heads_kv,
        dim=args.dim,
        page_size=page,
        num_pages=num_pages,
        max_blocks=pages_per_row,
        block_m=args.block_m,
        threads=args.threads,
    )
    kv_start = torch.zeros(args.batch, dtype=torch.int32, device=device)
    partial_o, partial_lse = partial(
        q, k4, v4, lut, table, seq, kv_start, scale, 1.0, 1.0
    )
    for _ in range(args.launches):
        if args.kernel == "partial":
            partial_o, partial_lse = partial(
                q, k4, v4, lut, table, seq, kv_start, scale, 1.0, 1.0
            )
        else:
            combine(partial_o, partial_lse, seq)
    torch.cuda.synchronize()
    print(
        {
            "batch": args.batch,
            "ctx": args.ctx,
            "repeat_page": args.repeat_page,
            "kv_gib": round(2 * module * args.heads_kv * args.dim * 2 / 2**30, 3),
            "block_m": args.block_m,
            "threads": args.threads,
            "max_splits": _max_splits,
        }
    )


if __name__ == "__main__":
    main()
