# r31 service Graph trace

- Device: Tesla V100-SXM2-16GB (SM70), isolated SGLang v1 PoC, LFM3 FP16.
- Decode CUDA Graph shape: batch 1; native Lean disabled; TileLang FULL decode enabled.
- Service log observed `M01_TL_DECODE_ACTIVE rows=1 heads=16 kv_heads=4 dim=128 page=256` and completed real generation requests.
- Kineto trace: `m01-e061-tl-graph-r31-TP-0.trace.json.gz`.
- Trace inspection: 25,218 total events, 3,107 GPU kernel events, 84 TileLang `main_kernel` events, 35 `_fwd_grouped_kernel_stage1`, 35 `_fwd_kernel_stage2`.
- This proves dispatch in the captured service path. It is a short smoke trace, not an E064b-matched performance or numerical acceptance result.
