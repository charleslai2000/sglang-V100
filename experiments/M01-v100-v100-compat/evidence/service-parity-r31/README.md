# E061 service graph smoke evidence — r31/r32

## Scope

Sequential batch-1 V100 service probes for the opt-in SM70 TileLang FULL decode path, with native Triton Lean explicitly disabled in both arms. This is graph-dispatch and output/selected-Logprob parity evidence only; it is not an E064b-matched performance result.

## Artifacts

- `m01-e061-tl-r31-parity-on.json`: TileLang on, 512-token prompt, 16 generated tokens.
- `m01-e061-tl-r31-parity-off.json`: same token IDs and settings, TileLang off.
- `m01-e061-tl-r32-16k-on.json`: TileLang on, 16,384-token prompt, 16 generated tokens.
- `m01-e061-tl-r32-16k-off.json`: same token IDs and settings, TileLang off.
- `../profiles/m01-e061-tl-graph-smoke-r31/m01-e061-tl-graph-r31-TP-0.trace.json.gz`: real service profiler trace from the TileLang-on Graph service; 84 `main_kernel` events, 35 each grouped-attention stage 1/2.

## Observed comparisons

| Prompt | Greedy IDs | Selected-token Logprob max / mean abs delta | TileLang-on reported decode rate | Native-off reported decode rate | E2E on / off |
|---:|---|---:|---:|---:|---:|
| 512 | exact match (16/16) | 0.005734 / 0.001157 | 151.12 tok/s | 154.43 tok/s | 0.2398 / 0.2321 s |
| 16,384 | exact match (16/16) | 0.009193 / 0.002831 | 134.36 tok/s | 102.52 tok/s | 28.051 / 28.102 s |

Each arm is a single request on separately started services. The long prompt includes ~28 s cold prefill, so `decode_throughput` is not a steady-state decode benchmark. Nonzero Logprob deltas have no accepted numerical tolerance here. Do not infer a performance win, exact numerical equivalence, cache behavior, E062 sharing, or migration readiness from these probes.
