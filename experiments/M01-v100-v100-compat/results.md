# M01 — results

## Upstream First patch disposition (2026-12-07)

| PoC patch | Class | Current disposition / evidence | M01 next validation |
|---|---|---|---|
| E049-derived width-7 Triton Conv | Compatibility specialization | Keep only fused SM70 K=7 decode: upstream AOT decode explicitly rejects width 7; use upstream shared Triton prefill, which passed tested V100 output/state parity. | No universal prefill override; retain narrow decode gate. |
| SM70 Torch activation fallback | Removed | Upstream `sgl_kernel.silu_and_mul` ran on V100; max absolute difference from Torch was 0.0078125. JIT probe failure is not selected in LFM3. | Do not restore absent selected-path failure. |
| SM70 Torch `small_copy` fallback | Keep narrowly on SM70 | Strict service reproduced Triton 3.5.1 `NoneType.type` for nested runtime strides; Torch fallback passed strict-check startup and inference. | Architecture-scoped; no generic override. |
| Server/cache/scheduler/resource design and defaults | Upstream architecture | No legacy architecture/defaults are being ported. Use v1.0 invariant checker and resolved Mamba checkpoint policy. |

This disposition is provisional where stated; do not interpret an unrun upstream-first case as accepted compatibility.

## Summary

A functional V100/SM70 LFM3 FP16 serving path now runs in an isolated port of the official SGLang `v1.0.0` source, but full compatibility acceptance is **INCOMPLETE**. Five compatibility/WIP commits on `e067-v1.0-v100-compat` are pushed; latest commit `fadd21af80` restores only the reproduced SM70 small-copy fallback. Activation override remains removed. Real V100 execution verified the standalone width-7 Conv oracle, service startup, OpenAI HTTP and Python SDK inference, and decode CUDA Graph capture/replay. Radix prefix hits, explicit Abort/resource reclamation, broad numerical parity, capacity, and comparable performance are not verified. Do not treat this as general V100 support or production acceptance.

## OBSERVED

### Baseline and isolated environment

- Upstream baseline: official SGLang `v1.0.0`, source SHA `168f85b3a1d85935da845cef2dd7fdd777329db1`; PoC patches are isolated under `source/` and do not alter the E066 fallback baseline.
- Hardware: Tesla V100-SXM2-16GB, SM70, Driver 580.196.07. No driver/system CUDA changes; model weights at `/data/t011/models_lfm3/lfm3` are reused via `/var/tmp/lfm3` symlink.
- Successful service stack: Python 3.12, PyTorch 2.9.1+cu128, Triton 3.5.1, CUDA toolkit 12.8.1 `nvcc`/`ptxas`, Transformers 5.19.0, Tokenizers 0.23.2, XGrammar 0.2.7, and prebuilt SM70 `sglang-kernel==0.4.3`. The isolated launcher supplies the needed Python overlay. The published official 0.4.11 wheel is not an SM70 artifact and attempts to load CUDA 13 libraries; bypassing version checks is PoC-only.
- A separate Torch 2.14.1+cu126/Triton 3.8.0 core smoke works on V100, but the successful SGLang service used the cu128 stack. No CUDA 13 was installed.

### Compatibility changes in the PoC source

- Reused E049's verified width-7 causal Conv implementation (`causal_conv1d_triton_w7.py`, `lfm3_conv.py`) and adapted v1.0 Mamba metadata, dispatch, and conv-state layout `[slot, D, K-1]`. LFM3/SM70 is opted into the path; other model architecture gates remain intact.
- Actual V100 width-7 prefill/decode oracle covered variable-length batches and nonzero initial state. Output and updated-state max errors were exactly zero against the Torch reference for tested cases. See `tools/conv_kernel_oracle.py` and `evidence/conv-kernel-oracle.log`.
- The SM70 Torch `small_copy` fallback is retained narrowly after a strict real-service reproduction of Triton 3.5.1 `NoneType.type` in nested runtime strides during CUDA Graph buffer fill. The activation override is removed: the selected upstream sgl-kernel SiLU path executes on V100. CUDA toolkit 12.8 is explicitly selected because the host default `/usr/bin/nvcc` is CUDA 12.0 and produced an SM70 BF16 JIT failure.
- These are scoped PoC adaptations, not upstream/generalized support. The upstream CuTe K=7 path itself was directly tested earlier with official CuTe DSL 4.8.0 on V100 and failed architecture lookup (`KeyError: 'sm_70'`). The shared official width-7 Triton attempt also failed (`col0` undefined); the separately validated E049 kernel is the implemented alternative.
- A true SGLang Engine SDK greedy-generation run (Radix and CUDA Graph disabled) and an official Hugging Face remote-code reference run completed for two prompts with aligned `repetition_penalty=1.0` and HF `use_cache=False`. The generated token IDs match exactly across all 16 output tokens for both prompts. Comparing returned selected-token logprobs on the first five generation steps gives max absolute deltas 0.00690 and 0.00364, respectively. This is positive output-level numerical parity for these probes, not all-vocabulary logits equivalence or a comprehensive model oracle. An earlier HF run with its model-default `repetition_penalty=1.1` diverged from SGLang; the discrepancy was configuration, not an established kernel defect. Evidence: `evidence/hf-reference-generate.json`, `evidence/sglang-greedy-reference.json`, `evidence/greedy-output-comparison.json`.

### Real V100 server and client inference

- FP16 SGLang server started from the patched v1.0 source; logs: `evidence/server-attempt12.log`, `evidence/server-graph-attempt1.log`, and `evidence/server-cache-attempt1.log`.
- Bounded non-radix server configuration: TP1, Triton attention, 4,096 KV tokens, max 1 running request, 256 Mamba slots, 0.72 static-memory fraction. Startup loaded weights in ~4.3 s, reported 3.52 GiB weight memory, allocated 0.08 GiB Conv state and 0.08 GiB KV K/V combined, and left ~11.67 GiB available at pool setup. Earlier unbounded-cache attempts `server-attempt8.log` and `server-attempt9.log` were killed with exit 137 after a 4.30 GiB Conv-state allocation; no resource checks were weakened. Bounded allocation was the subsequent successful approach.
- `/health` and model-info endpoints returned 200 in confirmed HTTP checks. Seven HTTP chat requests returned 200/`stop` across startup and Graph runs. The later cache-enabled service also passed health/model-info and two real HTTP chat requests. Responses to arithmetic and geography prompts were coherent, although the default template exposes chain-of-thought text before `</think>`; response style is not an accuracy oracle.
- Decode CUDA Graph: actual server captured the bs=1 target decode graph successfully in 2.80 s (`server-graph-attempt1.log`); subsequent decode logs explicitly report `cuda graph: True`. Prefill CUDA Graph was disabled automatically because LFM3 contains layers that do not use Standard GQA. Thus decode Graph has a positive smoke result; prefill Graph is unsupported/disabled in this configuration.
- Python OpenAI SDK client from the isolated M01 environment successfully made two identical requests to the radix-enabled service; both returned 79 total tokens and `stop`, in 0.993 s then 0.418 s. A repeated uncommon prompt also completed 3 times. However server logs reported `#cached-token: 0` for every request and SDK usage did not expose cached-token details. Timing improvement is not proof of prefix cache hits; Radix cache correctness/hit behavior remains unverified. Details: `evidence/sdk-graph-check.json` and `evidence/sdk-prefix-cache.json`.
- Explicit API Abort was exercised twice on active streams on the radix-enabled, decode-Graph service. In each case a stable `rid` was aborted through `POST /abort_request` (HTTP 200); streams terminated with `finish_reason={type: abort, message: Aborted}` after 19 and 15 generated tokens. Later SDK requests and Graph decode succeeded. This establishes request-level Abort behavior, but no post-abort scheduler pool-row inspection was collected, so full FULL/Mamba/Req resource reclamation is not proven (`evidence/sdk-abort-explicit.json`). An earlier HTTP disconnect smoke is separately retained (`evidence/sdk-abort-disconnect.json`).
- A cache-enabled server ran with 16,384 KV tokens and 256 Mamba slots; this left about 5.59 GiB available at pool setup. After two explicit Aborts, two further requests finished normally (`stop`), with scheduler logs showing `#running-req=0` at their prefill and `cuda graph=True` during decode. This confirms normal finishing and subsequent service liveness, but is not a max-capacity or sustained-load test and does not directly inspect idle pool rows (`evidence/normal-finish-service-check.json`).

### Reconciled background runs

- `bg_826da3b1299b64a4` exited 2 before server startup: `--cuda-graph-max-bs` was ambiguous between decode and prefill options.
- `bg_9baa5bfae92069f6` exited 1 at import: inherited system XGrammar lacked `AnyTokensFormat`; the isolated overlay later resolved the dependency mismatch.
- `bg_ed2aff8c37634f97` exited 2 at argument parsing: SGLang 1.0 removed `--disable-cuda-graph`; use the separate decode/prefill disable flags.
- `bg_9f696e86d7d94200` and `bg_c8f7929e9dc38208` exited 137 during unbounded-pool startup. The recorded logs show the 4.30 GiB Conv-state allocation and subsequent process kill.
- `bg_32003d4d89c0143d` exited 0: bounded non-radix service startup/run completed; service was later intentionally stopped.
- `bg_1380eef3c1794df5` exited 143 after the bs=1 Graph service had captured and replayed successfully; this was the intentional SIGTERM used to free the single V100 for cache-enabled tests, not a startup failure.
- `bg_78221924180713bd` exited 143 after its bounded Oracle HTTP server started; it was intentionally stopped to give the GPU to the isolated SGLang Engine SDK oracle. The SDK oracle subsequently ran successfully. GPU was 0 MiB after all runs, and no server process remained at reconciliation.

## Upstream First revalidation (real V100, Python 3.12 / Torch 2.9.1+cu128)

- **Activation fallback removed:** upstream `sgl_kernel.silu_and_mul` executed on V100 and matched Torch reference to max abs `0.0078125`. Standalone JIT activation compile failure is not on the selected LFM3 route.
- **SM70 `small_copy` fallback restored and pushed:** strict service reproduced Triton 3.5.1 `NoneType.type` on nested runtime strides in `_small_copy_kernel` during CUDA Graph buffer fill; strict-check service passed startup and inference after the scoped fallback.
- **Conv split:** v1.0 shared Triton K=7 prefill executed on V100. On four varied sequence lengths `[3,9,17,31]` with nonzero initial state, output and updated state both matched the Torch FP32 reference with max error `0`. The old unconditional K=7 prefill override is therefore not warranted for this tested layout. Conversely, v1.0 AOT decode update rejected K=7 explicitly (`only supports width between 2 and 4`), so retain the fused LFM3 width-7 decode kernel, scoped to the SM70 compatibility path; do not replace upstream general Conv implementations.
- **Checkpoint policy:** final run explicitly set `--mamba-radix-cache-strategy extra_buffer`; resolved server args: `uses_mamba_radix_cache=True`, `hybrid_cache_checkpoints_level=2`, default `mamba_track_interval=256`, LFM3 `mamba_chunk_size=256`, per-path Mamba state cap `1`, `max_mamba_cache_size=256`, Radix enabled, page size `1`, and native v1.0 UnifiedRadixCache with `FULL + MAMBA` components (`hybrid_ssm=True`). Int8 checkpointing was off. Do not infer SWA participation: startup reports `hybrid_swa=False` for this LFM3 config.
- **Real service configuration/run:** fixed cu128 service loaded LFM3 FP16 on V100, allocated FULL KV 16,384 tokens (K 0.17 GiB + V 0.17 GiB), Mamba 256 slots (Conv state 0.08 GiB; SSM 0), and left 11.41 GiB free at memory-pool end. Decode bs=1 CUDA Graph captured in 2.16 s and replay logs showed `cuda graph: True`; prefill Graph was disabled. One real `/generate` with logprobs returned HTTP 200 and generated 12 tokens. Evidence: `evidence/m01-upstream-first-server.log` (server stopped intentionally after the run; GPU returned to 0 MiB).
- **Cache attempts are still NOT a hit result:** exact-token 10-token and 1,024-token repeats, same and different `cache_salt`, all returned `cached_tokens=0`; scheduler recorded `#cached-token: 0`. IDs, input logprobs and output logprobs matched exactly across the requests, but this only validates no-hit behavior. The 1,024-token request ended after one generated token (`max_new_tokens=1`), so it did not create a Mamba checkpoint. Follow-up 4,096-token prompts completed 270 output tokens under checkpoint levels 2 and 3, crossing tracking boundaries, but seed/repeat/miss still returned `cached_tokens=0` and scheduler `#cached-token: 0`. A tokenizer-built, exact 1,024-token repeat with logprob collection after `logprob_start_len=1000` likewise returned zero cached tokens for seed, same-salt repeat, and different-salt miss; IDs, returned input logprobs, and output logprobs matched. This verifies no-hit request consistency only. Evidence: `evidence/m01-level3-cache-probe.json`, `evidence/m01-tokenizer-cache-probe.json`; cache insertion/matching remains unresolved. The Python TreeCore is selected because Torch 2.9.1 is outside Rust TreeCore support; investigate this active runtime path before claiming cache acceptance. E049 hot-prefix cached-token measurements are prior-version evidence and do not transfer to this v1.0 run.
- **Not yet done:** mixed FULL/SWA/Conv checkpoint restore (this model's service reports no hybrid-SWA pool), direct idle-pool inspection after ordinary finish/Abort/capacity pressure, successful cache hit + hit/miss logprob oracle, pool saturation, and matched E064 Prefill/Decode/TTFT/TPOT/throughput. Strict native busy-pool invariants remained enabled during tokenizer probe requests without checker errors; this does not replace direct idle-pool row inspection. Therefore no performance comparison or GO recommendation is established.

### Patch decisions

| Patch | Decision | Basis |
|---|---|---|
| Shared Triton K=7 prefill override | Remove from the universal dispatch in next patch | Native v1.0 shared Triton K=7 tested exact on V100; preserve existing upstream selection logic for other widths/devices. |
| LFM3 fused width-7 decode | Keep narrowly for SM70 | Native AOT K=7 decode gives an explicit width 2–4 rejection. Existing fused decode oracle is exact on tested output/state; custom decode is the only demonstrated executable K=7 path. |
| Torch activation fallback | Removed | Upstream SM70 sgl-kernel SiLU executes; JIT PTX probe is not the actual selected path. |
| Torch `small_copy` fallback | Keep narrowly for SM70 | Strict real-service run reproduced Triton 3.5.1 `NoneType.type` on nested runtime strides in `_small_copy_kernel`; fallback service passed strict checks and inference. No generic path change. |
| Legacy scheduler/cache/resource/default changes | Not ported | M01 uses v1.0 UnifiedRadixCache, checkpoint policy, and native invariant checker; no legacy runtime architecture imported. |

## Compatibility matrix

| Component | Real V100 result | Scope / caveat |
|---|---|---|
| Torch 2.9.1+cu128 + Triton 3.5.1 | Pass in LFM3 service | Toolkit 12.8 selected; not a pure independently installed runtime closure claim |
| Torch 2.14.1+cu126 + Triton 3.8.0 | Core arithmetic, kernel and Graph smoke pass | Not used for successful SGLang service |
| Width-7 causal Conv | Prefill/decode output and state match reference exactly in tested oracle | Not a full-model logits parity oracle |
| Full model greedy IDs / selected-token scores | 16/16 IDs match for each of two aligned prompts; first-five-step max selected-logprob delta 0.00690 / 0.00364 | Output-level spot check only; no all-vocabulary logit comparison |
| SGLang `v1.0.0` LFM3 FP16, TP1 | Service starts; HTTP and official OpenAI Python SDK requests complete | Requires PoC patch and compatible SM70 0.4.3 artifact; bypasses published kernel version gate |
| Decode CUDA Graph | bs=1 capture and replay observed | Prefill graph auto-disabled; graph/cache interactions not broadly tested |
| Radix prefix cache | Service ran enabled; repeated requests completed | Logs report zero cached tokens; hit correctness not established |
| Abort/disconnect | Explicit rid Abort returns 200 and stream terminates with abort reason; subsequent requests succeed | Post-abort FULL/Mamba/Req pool-row reclamation not inspected |
| FULL/Mamba capacity, memory ceiling | Small bounded pool allocations observed | No saturation/reclamation sweep or E064 comparison |
| E064 performance parity | Not run | No performance acceptance claim |

## INFERRED

- The observed missing SM70 artifact in official `sglang-kernel==0.4.11` and CuTe DSL's `sm_70` lookup failure necessitate a version/artifact-specific compatibility fork for this PoC; changing the LFM3 capability guard alone is insufficient.
- The successful decode CUDA Graph replay after serving requests is evidence that the scoped graph path is viable with the patched stack, but it does not establish cache or abort invariants.
- Repeated request latency decreases are consistent with warmup and/or device/runtime caches; because the scheduler reports zero cached tokens, they must not be attributed to Radix caching.

## UNRESOLVED / NOT ACCEPTED

- Comprehensive independent logits/token oracle across broader prompts, prefill/decode and prompt-length boundaries; current HF/SGLang check covers only two short greedy sequences and selected-token scores.
- Radix prefix cache hit correctness, cache reuse with mixed FULL/Mamba state, and eviction/reclaim safety.
- Direct post-Abort and post-normal-finish FULL/KV/Mamba/Req pool-row idle checks and resource reclaim conservation telemetry.
- Maximum safe Mamba/KV pool capacity, repeated lifecycle stress, and peak GPU memory under workload.
- Performance comparison against E064 under equivalent prompt/generation, cache, graph and memory settings.
- Prefill CUDA Graph (disabled by model/backend gate), multi-request/concurrent scheduling, and broader sampling/grammar paths.
- Chat template reasoning output is coherent but verbose; no formal quality/format acceptance was run.

## Bounded verdict

**PARTIAL FUNCTIONAL PoC; NOT ACCEPTED as V100 compatibility/performance delivery.** Real LFM3 FP16 inference works on V100 using official SGLang v1.0.0 as the base plus narrowly scoped compatibility commits. Standalone width-7 Conv output/state parity is exact; two aligned HF-vs-SGLang greedy probes matched 16/16 IDs, with small selected-token logprob deltas; decode CUDA Graph capture/replay and explicit request Abort succeeded. Cache logs report zero cached tokens, and FULL/Mamba/Req pool reclamation was not directly inspected. Capacity, broader correctness and E064 performance requirements remain open. Do not generalize to other models, GPUs, kernel wheel versions, or production conditions.

## PoC commits

- `7c3f2bf9e6` — Remove activation and small-copy workarounds (small-copy later restored narrowly)
- `fafcefe8364562a5c3d2c1a8608d5c3a8fe26e1b` — Enable LFM3 FP16 width-7 conv on SM70
- `a273b28fe37ed11591308a0b4b1165bbca78c305` — Original SM70 small-copy fallback (removed by `7c3f2bf9e6`)
- `afb3be8349a1c41f69a829a82dc63f99e96e5e5e` — Original Torch activation fallback (removed by `7c3f2bf9e6`)

- `fadd21af80` — Retain SM70 small-copy fallback after reproduced strict-service failure

Branch `e067-v1.0-v100-compat` pushed to `origin/e067-v1.0-v100-compat`; upstream official baseline and E066 fallback remain unchanged. Additional evidence is stored under `evidence/`.
