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

## M01 Level 2 completion recheck (2026-12-08, source `fadd21af8059`)

This later controlled run supersedes earlier statements that cache insertion/hits were not observed. It does **not** supersede the Logprob, resource-reclamation, capacity, or performance limitations below.

### OBSERVED

- Real V100 service used the isolated official SGLang v1.0.0 PoC at `fadd21af8059e3a47eddbb1253ece0b774987d33`, Python 3.12 / Torch 2.9.1+cu128 / Triton 3.5.1 / Transformers 5.19.0 / Tokenizers 0.23.2, `--hybrid-cache-checkpoints-level 2`, `--mamba-radix-cache-strategy extra_buffer`, Mamba track interval 256, page size 1, strict busy-memory checks, and the native Python `UnifiedTreeCore`. Startup explicitly reported `FULL + MAMBA`, `hybrid_swa=False` (so mixed SWA restore is not applicable/verified for this model/config).
- With a tokenizer-built seed of 1,024 input + 300 output tokens, actual checkpoint insertion created a 1,280-token radix node containing 1,280 FULL KV tokens and a Mamba state slot. A subsequent same-salt request over the exact 1,324-token sequence returned `cached_tokens=1280`; changing only the cache salt returned `0`. The observed `match_prefix` results were respectively `full_kv_hit_length=1280` and `0`. Both generated the same four output token IDs. Evidence: `m01-level2-seed-request.json`, `m01-level2-hit-request.json`, `m01-level2-hit-no-logprobs.json`, `m01-level2-miss-no-logprobs.json`, `m01-level2-hit-logprobs.json`, `m01-level2-miss-logprobs.json`, `m01-cache-tree-trace.jsonl` (ignored raw trace, retained in the working evidence directory).
- Hit/miss Logprob comparison with the cache hit beginning at token 1,280 produced identical generated IDs but **not identical Logprobs**: 43 valid returned input-logprob items had max absolute delta `4.6285e-4` (mean `7.5034e-5`); the four generated-token Logprobs had max delta `5.5300e-5` (mean `1.7456e-5`). This remains an acceptance failure/unresolved numerical effect, not evidence of cache corruption or a passing equality check. The no-hit comparison in `m01-covered-checkpoint-logprob-hit-miss.json` matched exactly but is not a cache-hit oracle.
- A low-overhead runtime observer sampled only pool-state changes. Under `max-total-tokens=8192`, FULL capacity 8192 and Mamba capacity 256: after six unique completed 1,324-token requests, idle counters showed FULL available/evictable `512/7680`, Mamba `250/6`, protected/session-held `0`, and Req free/size `1/1`. This is below configured capacity, not saturation. The initial pressure generator accidentally used the same arithmetic token-offset pattern as its seed and did not fill 8K capacity; those requests are not evidence of independent keys or eviction. Under `max-total-tokens=32768`, five unique 16,385-token prompts inserted 16,384-token nodes; after one such cached node, idle accounting showed `available=16384, evictable=16384`, Mamba `available=255, evictable=1`. No full-pool saturation or exact-key replay survival after eviction was established. Evidence: `m01-level2-capacity-pressure*.json`, `m01-level2-16k-capacity-pressure.json`, `m01-cache-tree-trace.jsonl`.
- Seven real streamed API requests were explicitly aborted while the 8K pool held six cached checkpoints; each Abort endpoint returned 200 and the client stream thread terminated. However the requests aborted after only a few generated tokens and the sampled idle Req free/size was already `1/1`; no before/after delta or row identity was observed. Direct post-Abort reclamation is therefore unproven. The same observer records Req free/size `1/1` after the normal completed cache probes, but likewise does not attribute a row transition to completion. Evidence: `m01-level2-abort-pressure.json`, `m01-level2-abort.json`, `m01-cache-tree-trace.jsonl` (ignored raw trace, retained in the working evidence directory).
- On the real V100 with a 32,768-token FULL pool, six independent uncached 16,385-token prompts (three non-streaming and three streaming, each with 128 output tokens) completed. Non-stream wall times were 29.925–30.273 s (128 generated token/s measured end-to-end: 4.23–4.28); streaming TTFT was 28.766–28.773 s and TPOT mean 9.382–9.386 ms. Cache telemetry was zero for these cold prompts. This is a real baseline measurement, not a matched E064 performance comparison: E064's relevant 16K result is c32/b32 warm or rotating traffic (hundreds to >1,000 tok/s) with different batch, cache, and request semantics. It is therefore **not comparable** and cannot support performance acceptance. Evidence: `m01-v100-16k-steady-perf.json`, `m01-v100-16k-stream-perf.json`, `m01-level2-16k-perf-server.log`.
- The configured 32,768-token FULL pool allocated 0.34 GiB K + 0.34 GiB V at startup; the Mamba state allocation was 0.08 GiB for 256 slots. This establishes configured allocation, not a maximum sustainable workload, unified FULL/SWA capacity, or a measured memory/performance tradeoff. The service reports no SWA pool for this LFM3 configuration.
- GPU services were stopped normally; final V100 usage returned to 0 MiB. The isolated source worktree remains on pushed `fadd21af8059...`; the root repository pins that commit through the `source/` gitlink only, without merging PoC source changes into the root tree.

### INFERRED

- Official Level 2 checkpoint donation and exact same-salt prefix matching work for the tested LFM3 route: the node contains both FULL and Mamba values, and native match telemetry agrees with the client cached-token count. This is bounded to the exact sequence/configuration above.
- Unique-prefix traffic consumes FULL and Mamba cache capacity while requests themselves return to idle; it is consistent with persistence of evictable cache state. It does not prove eviction under pressure or survival of a previously cached key.

### UNRESOLVED / NOT ACCEPTED

- Why hit-vs-miss Logprobs differ at sub-millithreshold scale despite identical output IDs; no tolerance or equivalence contract was established, so do not label Logprob consistency passed.
- Direct resource reclamation attributable to normal completion and Abort, especially simultaneous/saturated requests; invariant checks and idle snapshots alone do not establish row-level release causality.
- Actual capacity exhaustion/eviction followed by exact-key replay, and controlled capacity/performance sweeps. The 8K pressure run deliberately did not fill its configured pool; the 32K run tested long prompts but did not create enough simultaneous resident history to exhaust it.
- Matched E064 Prefill, Decode, TTFT, TPOT and throughput comparison using the same batch, prompts, cache hit ratio, graph, and memory settings. Current measurements are cold b1 service probes only.
- Unified FULL/SWA capacity impact: this LFM3 runtime has `hybrid_swa=False`; SWA pool restoration/capacity behavior was not exercised.

## Migration implementation WIP: Hybrid SWA and ShortConv metadata reuse (2026-12-08)

### Implemented and pushed in the isolated source tree

- Source commit `269c15cb80` recognizes only `Lfm3ForCausalLM` configs whose per-layer types are valid `conv/full_attention/sliding_attention`, with both attention types and a positive `sliding_window`. It excludes the 13 conv layers from KV layer lists; FULL IDs resolve to `[2, 6, 10, 14, 18, 22]`, SWA IDs `[4, 8, 12, 16, 20]`, with model attention still applying HF window 256 as SGLang distance 255. This uses v1.0 Hybrid SWA, native pool builder, layer check and UnifiedRadixCache; no legacy cache architecture copied.
- LFM3 Torch Conv-prefill now accepts `ForwardBatch.extend_seq_lens_cpu` and reuses it rather than performing `(query_start_loc[1:]-query_start_loc[:-1]).cpu().tolist()` independently in each of the 13 conv layers. The GPU-derived fallback remains for callers without CPU metadata. No pooling/state semantics changed.
- A first genuine V100 server run (`m01-hybrid-swa-smoke`) confirms the v1.0 native split boots and serves with both FULL/SWA pools under the existing 0.82 budget. Startup allocated 634,880 FULL tokens and 126,976 SWA tokens; 2,048 Mamba slots. Decode CUDA Graph was captured. b8/16K50 pure Decode produced 50.8 tok/s for 128 output tokens, with 131,072/131,080 cached tokens and zero history recompute. This is a smoke result only: it is not matched to previous single-pool capacity or E064b b32 output length. Evidence: `evidence/m01-hybrid-swa-smoke.json`.
- An E064b-style c32 four-turn Warm+Rotate run is in progress in the same worktree (`m01-hybrid-swa-c32-session`); do not infer result until its JSON and telemetry are complete.

### Validation still required

- Mixed FULL/SWA/Mamba cache restore, same-salt exact hit/miss, real eviction then replay, and strict resource accounting under the split.
- Matched same-budget single-pool vs native split allocated FULL/SWA capacity and performance; confirm whether 634,880 FULL tokens materially exceeds prior 403,968 at explicit Mamba cap 2,048 without harming SWA admission.
- Variable-length prefill / chunk continuation / conv-state parity after metadata reuse; profile and compare prefill against `fadd21af80` baseline.
- E064b-matched b32 graph-on Decode and c32 four-turn Warm/Rotate, including TTFT/TPOT, token ledger, recomputation and resource invariants.
- The first comparative smoke's active total-token budget includes the new 20% SWA ratio; the observed separate pool capacities are real startup results but not an E064b parity pass.

### OBSERVED


### OBSERVED

- The actual checkpoint config has 24 decoder entries: 6 `full_attention`, 5 `sliding_attention`, 13 `conv`; SWA window is 256, KV heads 4, head dim 128. The v1.0 PoC's `Lfm3Config.full_attention_layer_ids` includes both full and sliding layers, `Lfm3Attention` signals each window through `RadixAttention(sliding_window_size=...)`, and the short-conv layers use MambaPool. In current v1.0, native hybrid cache detection is model/config-driven (`mixed_sliding_layer_types`, model architecture recognition and `get_hybrid_layer_ids`), then `ModelRunner` validates that pool assignments match each `RadixAttention`. The report's LFM3 runtime logs say `hybrid_swa=False`; merely changing the generic `sliding_window` field or `swa_full_tokens_ratio` does not engage native pool splitting. Integrating it would require an isolated LFM3 recognition/config adapter plus exact layer-id agreement and the model's serving `sliding_window_size` resolution; do not mark this as zero-cost or change the M01 PoC for this assessment.
- Cache-capacity arithmetic for this config: at FP16, one token-position across one KV layer (K+V, 4 KV heads × 128 dims) is 2 KiB. One 16,384-token row therefore uses 192 MiB for the 6 full-attention layers and 2.5 MiB for 5 SWA layers retaining 256 positions. Without a split, storing 16,384 positions in all 11 attention layers would be 352 MiB; ideal window retention reduces the SWA portion by 157.5 MiB/request (64× fewer positions on those layers), before page alignment, request-table, graph, or allocator overhead. The six full layers still require their full history. These are geometry-derived estimates, **not a measured V100 pool allocation or capacity gain**. Under the observed 0.82 serving budget, no isolated native-SWA LFM3 start was run, so actual extra FULL-token capacity is unresolved.
- Decode ablation runner `tools/run_e064b_v1.py` now supports `--disable-decode-optimizations` and `--disable-cuda-graphs`. A real V100 b8/16K/50%-shared comparison at Mamba cap 2,048, Level 2, 256 page, 128 generated tokens and 99.99% cached history completed with both CUDA graphs disabled: TileLang E061+E062 on = 127.8 tok/s, median server decode step 39.073 ms; both off = 129.5 tok/s, median 38.795 ms (127 real b8 decode steps each). Thus at b8 eager, the combined optimization has no measured benefit; this does **not** rebut E061/E062's CUDA-graph b32 results, and does not isolate E061 vs E062. With graphs enabled, the same b8 workload reached 221.2 tok/s and 18.052 ms median step, confirming graph state materially changes the comparison. Evidence: `evidence/m01-decode-opt-{on,off}-b8-nograph.json`, `evidence/m01-decode-opt-on-b8.json`; the attempted graph-enabled off run did not finish within its foreground timeout, and is not evidence. A later repeated off run overlapped the stalled c32 diagnostic, failed startup at a 15,741 MiB peak, and is excluded (`evidence/m01-decode-opt-off-b8-repeat-startup-failure.log`).
- A bounded real-V100 c32 Warm reproduction (`b32`, 16K context/50% shared, Mamba cap 128, one-turn diagnostic workload) again stalled with the scheduler process at 100% CPU and V100 at 100% utilization / 15,353 MiB. `sudo py-spy dump` sampled the same active stack three times: `Scheduler.event_loop_overlap -> run_batch -> TpModelWorker.forward_batch_generation -> ModelRunner.forward -> EagerRunner._execute_extend -> Lfm3ForCausalLM.forward -> Lfm3DecoderLayer.forward -> Lfm3ShortConv.forward -> _conv_prefill -> _conv_prefill_torch -> causal_conv1d_fn`. A 12 s / 100 Hz CPU profile contained 1,718 samples (1,199 scheduler-profile samples); 1,167 top-frame samples were `Lfm3ShortConv._conv_prefill_torch`. The sampled code executes `query_start_loc[1:] - query_start_loc[:-1]` followed by `.cpu().tolist()` and dispatches the width-7 Triton path; each of the 13 conv layers invokes this per extend. No cuDNN/NCCL collective appears in the captured stack. This is a concrete hot path and a plausible local performance cause, but a 12 s sample does not prove it is the sole root cause or that reusing metadata alone resolves the stalled workload. Stack/profile evidence: `evidence/m01-c32-prefill-stack.txt`, `evidence/m01-c32-prefill-cpu-profile.speedscope.json`.
- The diagnostic process was terminated after sustained no-progress and began competing for GPU memory; a subsequent concurrent boot attempt hit an OOM attributable to that still-running diagnostic PID. The orphan scheduler/server were then terminated and GPU returned to 0 MiB. No code in official or PoC model/cache/scheduler sources was modified during this investigation.

### INFERRED

- Native v1.0 Hybrid SWA could reduce retained KV on the five 256-token sliding layers, but cannot shrink the six FULL layers or Mamba conv-state reservation. Its practical FULL-token capacity gain depends on how the allocator rebalances the same static budget and whether SWA storage consumes separate capacity; only a real v1.0 startup with LFM3 layer split can determine that. Avoid claiming the ideal 64× window ratio as a 64× total cache or serving-capacity gain.
- The c32 scheduler symptom is not an idle event-loop spin at the time of sampling: the loop is inside actual LFM3 extend forwards and the GPU is saturated. Repeated Python-to-host `query_start_loc` conversion and width-7 per-token Triton Conv are a credible dominant cost. The narrowly targeted candidate for a separate follow-up is passing/reusing CPU sequence lengths from existing `forward_batch.extend_seq_lens_cpu` / metadata and measuring the K=7 prefill path—not a generic scheduler change. That fix is not implemented or accepted here.

### UNRESOLVED

- Cost and acceptance of declaring the LFM3 layer split in official v1.0: exact upstream model-config hook needed, correct per-layer `sliding_window_size`, V100 allocation under the same 0.82 budget, and real maximum FULL-token capacity/saturation have not been run. The report's current `hybrid_swa=False` observation stands.
- The matched E061/E062 c32 graph-enabled ablation is unmeasured. The only new valid ablation is eager b8; cannot extrapolate it to b32, CUDA Graph, or E064's serving objective. The b8 eager traffic provides no reason to port additional kernels into M01.
- The scheduler hot path is localized, but no controlled before/after test isolated CPU length conversion vs K=7 Triton execution, no completed c32 Warm/Rotate acceptance exists, and no upstream defect is proven. It is a candidate for a local model-path performance fix, not evidence that a general scheduler defect exists.


### OBSERVED

- Reused E064b's exact context generator and `decode/warm/rotate` clients, 16,384-token context, 50% common prefix, b32/c32, 256 decode tokens, four 64-token session turns, page 256, seed 7, CUDA Graph bs32, `SGLANG_TL_DECODE=1` and `SGLANG_TL_SHARED_DECODE=1`. v1.0 was additionally aligned to E064's `--swa-full-tokens-ratio 0.2`, Level 2 Mamba radix checkpointing and `mem-fraction-static=0.82`. Pool sizes differ by runtime allocator and are reported, not normalized away. Evidence/tool: `tools/run_e064b_v1.py` and `evidence/v1-16K50-*.json`.
- E064b baseline `opt-16K50-L1.json`: Decode 1,235.6 tok/s (6.63 s), Warm 1,139.4 tok/s (7.19 s), Rotate 382.8 tok/s (21.40 s). Baseline decode/cache ledger was 524,288 / 524,320 tokens (99.99%); Warm 2,110,112 / 2,110,464 (99.98%); Rotate 2,172,533 / 2,235,196 (97.20%).
- v1.0 with an explicit PoC `--max-mamba-cache-size=2048` produced 403,968 FULL KV tokens, 2,048 Mamba slots (0.61 GB conv state), 2.60 GB reported post-graph free memory, and 15,185 MiB startup peak. E064's recorded pool is 654,080 FULL tokens: v1.0 has 38.2% fewer FULL tokens under this explicit small-state setting. On the aligned b32 Decode run, v1.0 generated 8,192 tokens in 18.88 s = 433.9 tok/s, 99.99% cached (524,288/524,320), versus 1,235.6 tok/s on E064b (2.85x slower). This is valid as a measured selected configuration but not the production-default Mamba sizing.
- With v1.0's default Mamba sizing (`--max-mamba-cache-size` omitted), real startup allocated 14,467 Mamba slots / 4.30 GB conv state but only 227,840 FULL KV tokens (2.39 GB each for K/V), with the same 15,185 MiB peak and 2.60 GB post-graph free memory. This is 65.2% fewer FULL tokens than E064b. Two independent repetitions of aligned b32 Decode produced 19.3 and 19.2 tok/s respectively over ~425 s, each reporting 360,448/524,320 cached tokens (68.75%); 163,840 history tokens were recomputed. The per-row latency range was ~277.6–424.7 s. Scheduler traces show queued prefill and later decode; this is real end-to-end workload evidence, not a pure decode-kernel throughput measurement. The repeated result demonstrates poor service performance and cache residency for this M01 sizing/workload under the stated conditions.
- A separate fresh-server capacity-budget probe with the same 0.82 memory fraction and default Mamba sizing completed a cold 8K+1-token prefill/decode request; the full uncapped startup allocation is in `evidence/v1-capacity-budget-082.json`. No artificial `--max-total-tokens` cap was applied. This establishes allocated capacity, not maximum safe saturation.
- Two c32 Warm attempts under the default Mamba cap (14,467 slots) did not finish before client disconnection. A diagnostic one-turn attempt produced rows for 25/32 requests, 100 tokens total, 356.79 s, 0.3 tok/s; all completed rows took 265–269 s and reported only 8,192–16,384 cached tokens out of 16,392. Clean repeats with explicit Mamba caps of 2,048 and 128 both returned zero rows after `RemoteDisconnected`; the 128-slot run raised FULL KV capacity to 431,104 tokens. In these runs scheduler CPU reached ~100% while GPU sat at 0%, after an initial `Decode batch` (1.47–1.90 tok/s) and with no subsequent batch logs: an observed progress-free scheduler spin under c32 session/cache pressure, not valid throughput. Independent b1 and b4 controls with the same 16K session shape returned successfully (4/4 rows, 99.95% cached; b4 one-turn wall 2.17 s for 16 output tokens). Exact scheduler loop cause remains unresolved. Evidence JSON includes `v1-16K50-c32-warm-diagnose.json`, `v1-16K50-c32-warm-smallmamba.json`, and `v1-16K50-c32-warm-lowcap-4.json`; raw logs remain outside git.
- The adjusted E064b wrapper and complete machine-readable Decode/capacity evidence were committed and pushed in `68142aa00b`; default-sizing repeat evidence is the current follow-up WIP pending commit.

### INFERRED

- Default v1.0 Mamba reservation competes materially with FULL KV pool size in this workload: default sizing allocates 14,467 state slots but reduces FULL KV capacity to 227,840 tokens. The aligned E064b workload requires the private 8K suffixes for 32 rows (262,144 tokens) plus shared prefixes and temporary decode growth; its observed client cache coverage falls to 68.75%, matching the scheduler's long queued-prefill/recompute behavior. This explains the performance collapse more plausibly than the Mamba state kernel alone, but the experiment does not isolate the allocator as the only cause.
- Even with Mamba deliberately bounded to 2,048 slots, observed v1.0 FULL capacity is below E064b and Decode remains 2.85x slower at near-identical cache coverage. Further runtime/kernel profiling is needed to assign the residual gap; do not infer a single cause from throughput alone.

### UNRESOLVED

- The M01 8K independent-prefix eviction/survival and row-reclamation causal tests remain unproven; prior 8K evidence did not fill the pool. Startup capacity figures and cache-hit percentages do not substitute for exact-key replay after observed eviction.
- E064b-matched four-turn c32 Warm and Rotate have no comparable accepted metrics. Warm diagnostics yielded either 25/32 first-turn rows at 265–269 s per row, or zero rows with a scheduler CPU spin under 2,048-slot and 128-slot Mamba caps. The initial Warm run consumed 3,613 s before measurement. A bounded one-turn Rotate diagnostic succeeded at 16.4 tok/s with 32/32 rows and 99.95% cached; a full four-turn Rotate run at the same 128-slot cap then ran 990.55 s, returned zero rows, and showed the same scheduler spin. The one-turn result is not comparable to E064b's four-turn 382.8 tok/s. b1/b4 controls pass but do not validate steady c32 Warm. These constraints remain unresolved, not passed.
- No E064-like 654,080-token FULL pool was attained under the v1.0 0.82 memory budget; no configuration sweep is authorized by this result. Do not increase static memory fraction or weaken safety checks to force a target.
- Hit/miss Logprob delta (~4.63e-4 input and ~5.53e-5 generated) remains without an agreed numerical contract; do not change official cache code absent a new defect reproduction.

## Final recommendation

**Migration work is active; production replacement remains NO-GO pending acceptance.** The prior bounded decision did not terminate migration. This WIP implements the first isolated LFM3 native Hybrid SWA adapter and reuses ForwardBatch CPU lengths, with an initial real V100 split-pool smoke. It is not yet accepted: mixed-state cache lifecycle, performance comparisons, and matched c32 workload runs remain required.

## Bounded verdict

**NO-GO for migration/production adoption.** The accepted 1,280-token Level 2 hit and scoped compatibility patches remain valid. The real V100 matched Decode workload shows substantially lower FULL KV capacity than E064b and either a 2.85x throughput regression even with a PoC-sized Mamba cap, or severe recomputation and ~19 tok/s under default Mamba sizing. Four-turn Warm/Rotate acceptance remains unmet; a one-turn Rotate control succeeded but the four-turn run entered scheduler spin. Exact eviction/replay and attributable resource reclamation are still unverified, and hit/miss Logprobs have a small unexplained delta. Preserve upstream cache code and Upstream First patches; do not migrate Cognitive Runtime or legacy architecture. This decision does not claim the unrun eviction/session criteria passed.

## PoC commits

- `7c3f2bf9e6` — Remove activation and small-copy workarounds (small-copy later restored narrowly)
- `fafcefe8364562a5c3d2c1a8608d5c3a8fe26e1b` — Enable LFM3 FP16 width-7 conv on SM70
- `a273b28fe37ed11591308a0b4b1165bbca78c305` — Original SM70 small-copy fallback (removed by `7c3f2bf9e6`)
- `afb3be8349a1c41f69a829a82dc63f99e96e5e5e` — Original Torch activation fallback (removed by `7c3f2bf9e6`)

- `fadd21af80` — Retain SM70 small-copy fallback after reproduced strict-service failure

Branch `e067-v1.0-v100-compat` pushed to `origin/e067-v1.0-v100-compat`; upstream official baseline and E066 fallback remain unchanged. Additional evidence is stored under `evidence/`.
