# M01 — results

## 2026-12-12 状态修订（现行结论）

**M01 基础性能迁移 GO；生产替换尚未验收（NO-GO）。** 本文早期章节（`M01 Level 2 completion recheck`、`WIP: ShortConv ...`）中的性能失败结论已被后续真实 V100 实测取代，保留作历史记录，不再作为现行判断：

| 早期结论 | 现行实测（详见“专项 Attention 迁移（2026-12-12）”） |
|---|---|
| b32 Graph Decode 2.85x 慢（433.9 vs 1,235.6 tok/s） | b32 Decode 18.90 ms/step（16K/50）vs E064b 19.64；16K/75 14.87 vs 15.50；32K/75 20.92 vs 23.17 |
| c32 16K Warm 26.0 / Rotate 15.8 tok/s，有效负结果 | c32 Warm **1,284.0** / Rotate **688.4** tok/s（E064b 1,139–1,154 / 429），缓存 99.98% / 97.2%，0 重算 |
| E062 共享 decode 内核缺失 | 已接入 v1.0 PoC；r116 trace 实测 122 step × 6 FULL 层 = 732 prefix + 732 suffix + 732 merge |
| 增量 Extend 7.27 s、16K 冷 prefill 28.19 s | 增量 Extend **270.6 ms**（26.9x）；16K 冷 prefill **1.378 s**（20.5x） |

**保留项（不因本次 GO 关闭）：**

- 数值异常点：16K/75% row4 offset50 单点 `|Δlogprob|` 0.168（greedy 未变，内核差 ≤1 fp16 ulp）；所有 greedy 翻转只发生在精确/半 quantum 近平分点。无通用数值容差合同。
- 容量限制：b32/32K/50% 不驻留（85.4% cached、153,344 重算），是驱逐/余量悬崖，不是内核缺陷；不改通用驱逐策略、不提高内存预算。长上下文正式证据为 b24/32K/50%（99.67%）与 b32/32K/75%（100%）。
- 生产替换仍未验收：Scheduler/Cache 架构迁移、E066 认知执行链、全量回归不在基础性能专项内。
- 不再开展 Attention 专项优化。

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

## WIP: ShortConv execution-path performance and Hybrid SWA (2026-12-08)

### Confirmed kernel findings

- V100 CUDA Event microbenchmark (`tools/bench_shortconv_stride.py`) isolates the Torch fallback's actual K=7 Triton input. For D=2048 and 16,384 prefill tokens: legacy non-contiguous transpose view (stride `(1,2048)`) measured 0.298 ms median kernel time; `.contiguous()` (stride `(16384,1)`) measured 2.106 ms and adds a 0.703 ms transpose/copy. For 8×2048 and 32×512 sequence distributions, view kernel was 0.296/0.332 ms vs packed 1.922/1.934 ms. Outputs and states matched exactly. Cold first invocation timings include Triton compilation: ~1,978 vs 526 ms in the first shape, ~606 vs 554 ms for 8×2048, ~603 vs 574 ms for 32×512; these are specialization/JIT costs, not steady kernel latency. Length-1 decode-like shape showed view 0.165 ms vs packed 0.152 ms, confirming the meaningful regression is prefill.
- Removed `.contiguous()` in PoC commit `1cf12ecb46` (`Avoid contiguous copy in LFM3 short conv prefill`). Variable-length metadata oracle passed again with the non-contiguous view, both fresh zeroed and carried state, output/state max errors 0. This fix removes one full D×T copy and restores feature-lane stride for K=7.
- Existing LFM3 PoC was already dispatching pure `ForwardMode.DECODE` to its fused decode kernel. Investigation found `ForwardMode.MIXED` instead entered `_conv_prefill` for every packed token. Added separate prefix-Prefill and 1-token decode-tail dispatch in commit `6797b045ab`; pure EXTEND uses the prior metadata object and was explicitly restored after a first V100 service launch exposed that attention metadata is generic ForwardMetadata outside MIXED. Corrected dispatch is `61e2c8edee`. V100 same-row microbench uses eight 512-token prefill rows plus 24 one-token decode rows, identical projections/weights/cache indices/initial state. Event medians after prewarm: transpose-view Prefill 0.222 ms, explicit transpose copy 0.206 ms, contiguous Prefill 0.685 ms, fused Decode 0.152 ms, split dispatch 0.336 ms, all-Prefill control 0.219 ms. Prefill output and final Conv state match exactly; decode maximum absolute error is 0.03125 from fp16 operation ordering (checked with atol .04 / rtol .002). JIT is excluded from medians; events capture queued GPU execution, not host-side scheduler delays. This confirms the dispatch and state semantics but is not a service-level throughput claim.
- A real cold b1 16K Prefill completed with no cached prompt tokens: end-to-end wall time 28.10 s for 16,384 tokens. Forward-pass spans show eight 2,048-token EXTEND forwards with GPU span time increasing 770, 1,552, 2,331, 3,114, 3,897, 4,681, 5,460, 6,234 ms as context grows; aggregate sampled GPU forward time is ~28.0 s. This establishes an attention/context-length-dominated service cost remains after fixing Conv layout: the K=7 microbench improvement alone does not materially fix 16K service prefill. CUDA graphs are disabled for Prefill because hybrid attention layers do not apply Standard GQA. Evidence: `evidence/m01-hybrid-swa-b1-16k-cold-prefill-strided.json`. The earlier cached 1-token extension result (`m01-hybrid-swa-b1-16k-prefill-strided-r2.json`) is not cold prefill evidence.
- Retried aligned b32 Decode after ShortConv fixes. Two 32-row history setups (concurrency 4 and serial) failed to settle before reaching Decode; neither is a performance result (NOT_RUN). The bounded history4 reproduction exposed the ShortConv tracking shape defect: the old metadata contract paired a `[2,2048,6]` source with an invalid destination view `[1,2049,2048,6]`. The fix is in `source/python/sglang/srt/layers/attention/linear/short_conv_backend.py` and `source/python/sglang/srt/models/lfm3.py`, commit `844179d019`. V100 checkpoint-content oracle passed multi-row, chunked, cache-hit-extend, and device-mask-fallback cases with exact destination/source agreement; tracking suite passed 15 tests/98 subtests.
- Fixed-source history4 service run completed with exit code 0 and no shape traceback (`evidence/m01-hybrid-swa-b32-decode-trackfix-history4.json`). It warmed 4/32 distinct rows (history setup 88.29 s, 65,536 prompt tokens, 24,576 cached; setup reported `rows_resident=0`) and then submitted 32 decode requests. Despite CUDA Graph being active for b32 Decode, rows averaged 594.05 s; total throughput was only 6.9 tok/s for 4,096 generated tokens. Cache coverage was 286,720/524,288 (54.69%), with 237,568 history tokens recomputed; rows saw only 8,192 or 14,336 cached tokens. This is a completed negative service measurement, not a matched residency case.
- Full 32-row history setup also completed without ShortConv shape failure (`evidence/m01-hybrid-swa-b32-decode-trackfix-history32.json`). One-pass warmup took 652.18 s (253,952/524,288 cached) and reported zero rows fully resident; following Graph Decode averaged 649.72 s/request, 6.3 tok/s, and 50% cache coverage, with all rows at 8,192 cached tokens. This was a completed negative run.
- A repeat with two warm passes and `history_new_tokens=1` completed (`evidence/m01-hybrid-swa-b32-decode-trackfix-history32-r3.json`) but still did not meet full-residency acceptance: setup took 1,296.77 s, reported `rows_resident=0`, 262,144/524,288 cached across the last pass; decode cache coverage was 412,928/524,288 (78.76%), with 19 rows at 16,128 cached and 13 at 8,192. Graph Decode averaged 282.66 s/request and 14.5 tok/s for 4,096 output tokens; history recomputation was 111,360 tokens. No shape traceback occurred and cleanup left no server processes / 3 MiB GPU usage. This is a valid negative workload measurement, not the E064b-matched 99.99%-resident result. The `rows_resident=0` field reflects the harness's strict threshold (prompt minus 1) and does not contradict the individual 16,128-token cache readings; those are page-aligned hits but short of 16,383. Why 13 private suffixes are evicted or not reused is still unresolved. E064b reference is 1,235.6 tok/s at 99.99% cached; the M01 measurements are not performance-comparable. Cache lifecycle and four-turn c32 acceptance remain open.

### Hybrid SWA and ShortConv service status

### Implemented and pushed in the isolated source tree

- Commits `269c15cb80`/`8fa90816f1` recognize only `Lfm3ForCausalLM` configs whose per-layer types are valid `conv/full_attention/sliding_attention`, with both attention types and a positive `sliding_window`. Follow-up `e878bd2ceb` adds Lfm3Config to `mamba2_config`, registers the native ShortConv sidecar, and dispatches both FULL and SWA attention layer IDs through the full-attention child so it can route each layer through its Hybrid SWA pool. The V100 c32 server passed CUDA Graph capture and initialized UnifiedRadixCache with FULL/SWA/MAMBA components. Desired IDs are FULL `[2, 6, 10, 14, 18, 22]`, SWA `[4, 8, 12, 16, 20]`, with window 256 represented as SGLang distance 255.
- LFM3 Torch Conv-prefill now accepts `ForwardBatch.extend_seq_lens_cpu` and reuses it rather than performing `(query_start_loc[1:]-query_start_loc[:-1]).cpu().tolist()` independently in each of the 13 conv layers. The GPU-derived fallback remains for callers without CPU metadata. V100 `shortconv_metadata_oracle.py` compared the reused metadata path and fallback path against a Torch depthwise reference on variable lengths, fresh zeroed states and nonzero carried states; output and state max differences were exactly 0 for tested cases. The first oracle attempt used random nonzero values in slots marked fresh and failed, correctly reflecting the kernel's read of state; the rerun models MambaPool's fresh-slot zeroing contract. This proves numerical equivalence for those shapes, not reduced service latency or chunked full-model performance.
- A first genuine V100 server run (`m01-hybrid-swa-smoke`) confirms the v1.0 native split boots and serves with both FULL/SWA pools under the existing 0.82 budget. Startup allocated 634,880 FULL tokens and 126,976 SWA tokens; 2,048 Mamba slots. Decode CUDA Graph was captured. b8/16K50 pure Decode produced 50.8 tok/s for 128 output tokens, with 131,072/131,080 cached tokens and zero history recompute. This is a smoke result only: it is not matched to previous single-pool capacity or E064b b32 output length. Evidence: `evidence/m01-hybrid-swa-smoke.json`.
- Before backend registration, c32 graph capture failed (`Mamba2AttnBackend's forward is called directly instead of through HybridLinearAttnBackend`). Corrected registration fixed graph capture; the server booted with FULL=634,880, SWA=126,976 tokens, Mamba=2,048 slots and UnifiedRadixCache FULL/SWA/MAMBA components. Serial history warmup stalled beyond 8 minutes; the bounded-parallel rerun progressed into warm requests but 32 concurrent 16K generate calls exceeded the harness's 1,800-second per-request timeout and raised socket timeouts before a complete result JSON was written. These attempts establish backend boot compatibility, not workload performance. An earlier session-wave attempt failed startup before readiness (`evidence/m01-hybrid-swa-c32-session-wave.json`, `boot.ok=false`). Current c32 acceptance remains unresolved; investigate bounded waves with longer per-call deadline and independently verify history hits before proceeding to four-turn measurements.

### Validation still required

- Profile/compare full-model cold prefill against the previous source under identical prompt, context, chunk size, and pool settings; ShortConv K7 microbench gain is small relative to measured 28.10 s total and attention/context scaling dominates.
- Diagnose/fix full-history b32 residency: repeat warmup improved coverage from 50% to 78.76%, but setup still reported zero fully resident rows; decode had 13/32 rows at only the shared 8K prefix and 19/32 at 16,128 of 16,384 tokens. E064b-matched high-residency Graph Decode remains unverified.
- c32 four-turn Warm/Rotate after ShortConv metadata fix, with cache hit and lifecycle telemetry.
- Mixed FULL/SWA/Mamba cache restore, same-salt exact hit/miss, real eviction then replay, and strict resource accounting under the split.
- Matched same-budget single-pool vs native split allocated FULL/SWA capacity and performance; confirm whether 634,880 FULL tokens materially exceeds prior 403,968 at explicit Mamba cap 2,048 without harming SWA admission.
- Variable-length prefill / chunk continuation / conv-state parity after metadata reuse; profile and compare prefill against `fadd21af80` baseline.
- E064b-matched b32 graph-on Decode and c32 four-turn Warm/Rotate, including TTFT/TPOT, token ledger, recomputation and resource invariants.
- The first comparative smoke's active total-token budget includes the new 20% SWA ratio; the observed separate pool capacities are real startup results but not an E064b parity pass.

### OBSERVED


### ShortConv checkpoint metadata repair (2026-12-08, PoC `844179d019`)

- **Root cause:** LFM3 used `Mamba2Metadata.conv_states_mask_indices` (a per-row mask/index view from the Mamba metadata path) as though it were a one-dimensional list of physical Conv checkpoint destination slots. The assignment therefore paired a 2-row `[2, 2048, 6]` source with an incorrectly indexed destination view `[1, 2049, 2048, 6]`. This metadata contract was invalid for LFM3's ShortConv sidecar.
- **Fix location:** `source/python/sglang/srt/layers/attention/linear/short_conv_backend.py` now resolves tracked-row indices and selects the translated per-forward `mamba_track_indices` physical slots; it reuses the base backend's source-position plan verbatim (both CPU-mirror and device-mask fallback are supported) and checks row counts. `source/python/sglang/srt/models/lfm3.py` now obtains layer state and indices via `conv_state_metadata`, writes checkpoint state only to the explicit destination vector, and raises on missing/malformed metadata rather than reshaping or suppressing errors. Mixed prefill row counts derive from the ForwardBatch CPU extend lengths, not `Mamba2Metadata`-only fields.
- **Focused verification:** isolated V100 oracle `tools/shortconv_checkpoint_oracle.py` verified multi-row destinations `[401,402,403]`, chunked-prefill `[411,412,413]`, and cache-hit-then-extend `[421]`; the actual selected source positions and stored `B*x` checkpoints matched exactly (max error 0.0, all finite). Existing metadata suite: 15 tests / 98 subtests passed. The first oracle attempt surfaced FP16 overflow in deliberately unbounded synthetic inputs; the test values were bounded and rerun, not treated as a source failure.
- **Real service regression:** original b32 history4 reproduction on the fixed source is running as `m01-hybrid-swa-b32-decode-trackfix-history4` on port 31432. At latest inspection the service was ready and had processed multiple 2,048-token chunks and an 8,192-token cache hit, with no recurrence of the previous shape traceback; full history setup and Decode are not yet complete and no throughput result is claimed. Evidence target: `evidence/m01-hybrid-swa-b32-decode-trackfix-history4.json`; server log `/var/tmp/m01_e064b_v1_m01-hybrid-swa-b32-decode-trackfix-history4.log`.
- Source commit `844179d019` is pushed to `origin/e067-v1.0-v100-compat`. Root `source/` gitlink and this report update are not yet committed. Cache recovery/eviction, resource conservation, matched performance acceptance, and c32 Warm/Rotate remain outstanding; migration verdict stays **NO-GO**.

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

### Streaming Session concurrency diagnosis and repair (2026-12-09; PoC fix `beb163d650`)

- The c32/16K `m01-hybrid-swa-c32-trackfix-warm-rotate` process was terminated with SIGTERM after its runner stayed blocked. Its server log shows 32 successful `/open_session` calls and 32 successful first-turn `/generate` responses; there are no `/close_session` requests because each worker is waiting on turn 1. The turn is submitted before the SIGTERM, but no second-turn HTTP response is recorded. This establishes that absence of close logs alone did not indicate a close failure.
- Added opt-in JSONL client trace in `experiments/E064b-service-perf/tools/bench.py` for `session_opened`, per-turn submission/completion, HTTP headers/body and JSON parsing; close now records success/failure and propagates close errors. Added `--history-setup none` so short session repros skip long history prefill. `run_e064b_v1.py` retains the native Hybrid SWA, CUDA Graph, and cache configuration by default.
- A real V100 b1, 512-token, two-turn Warm control passed with native Hybrid SWA/graph/cache settings: turn 0 returned 200 and parsed, turn 1 with `input_ids=[]` returned 200 and parsed, cached 521/522 prompt tokens, and `/close_session` released 11 tokens. The run took 0.24 s for four generated tokens; this is a lifecycle control, not a performance result. Evidence: `evidence/m01-session-c1-short-warm-r2.json`, `evidence/m01-session-c1-short-warm-diagnostic.json`.
- A passive isolated observer captured the missing boundary. On c32 Warm, all 32 second-turn requests returned from TokenizerManager `_send_one_request`, were pulled by `SchedulerRequestReceiver`, and produced Scheduler `Session.create_req` events with `inflight=False→True`, one turn and no abort. No second-turn `Session.finish_req` followed. Captured scheduler state was `req_rows_available=0`, `allocatable=0`, `waiting=32`, `running=0`, with 32 active sessions; GPU utilization stayed 0% while Scheduler CPU stayed near 100%. This establishes request-row budget starvation—not missing IPC delivery, ShortConv failure, or Session request construction—as the cause. Valid raw trace: `/var/tmp/m01-session-boundary-m01-session-c32-boundary-r2.jsonl`; scheduler stack: `/var/tmp/m01-session-c32-boundary-r2-scheduler.stack.txt`; capacity trace: `/var/tmp/m01-session-boundary-m01-session-c32-capacity-r2.jsonl`. `evidence/m01-session-c32-capacity-r1.json` records a later observer-startup failure and is not runtime evidence.
- The row-budget bug was that streaming Session turns borrow their session-owned request row, while prefill admission counted only free rows. Once 32 initial turns pinned all 32 rows (`max_running_requests=32`), continuations waited but were treated as requiring unavailable new rows. The scheduler built no batch; clients waited for responses and never reached close. This explains earlier c32 Warm/Rotate stalls when they reached the same full-row state.
- Applied the narrow row-budget fix already tested in root commit `1f0ce045b7`: count waiting streaming-session borrowers as held rows in the allocatable-row check and count a candidate borrower in prefill admission. PoC commit `beb163d650` (`Count streaming session borrowers in row budget`) is pushed to `e067-v1.0-v100-compat`. This changes scheduler row accounting only; no ShortConv or allocator modifications.
- On the patched PoC, the same real-V100 short-context c32 two-turn Warm completed all 64 turns and all 32 closes: 3.56 s workload wall, 128 generated tokens, 36.0 tok/s, 69.19% cache-ledger coverage; turn 1 reused 521/522 tokens and no history tokens were recomputed. Four-turn c32 short-context Rotate also completed all 128 turns and 32 closes: 4.98 s, 256 generated tokens, 51.4 tok/s, 84.26% cache coverage. GPU/server cleanup succeeded. These are liveness/cache-reuse controls, not E064b performance acceptance. Evidence: `evidence/m01-session-c32-rowbudget-fix-r1.json`, `evidence/m01-session-c32-rowbudget-rotate-r1.json`.
- A short-context c32 non-session b32 Decode control completed all 32 requests in 2.8 s (64 generated tokens; 22.9 tok/s; no history setup, only 39.0% cached). This is a liveness control, not performance acceptance. A matched c32 short Rotate session run also reproduced the stall: all 32 turn-0 responses parsed, all 32 nonempty turn-1 requests were submitted, and no turn-1 response/close occurred. Evidence: `evidence/m01-session-c32-short-ordinary-control.json`, `evidence/m01-session-c32-short-rotate-diagnostic.json`.
- Root cause and minimal reproduction are now established, and the targeted fix passes short c32 Warm/Rotate on a real V100. This does not yet validate long-context capacity contention or E064b-matched behavior; proceed with 16K b32 Graph Decode, c32 four-turn Warm/Rotate and cache/resource gates before reassessing migration. No upstream production code was changed.

### Post-fix long-context validation (2026-12-09)

- E064b-shaped 16K/50% c32 Warm with four 64-token turns completed twice on the row-budget-fixed PoC: each run processed 128/128 turns and generated 8,192 tokens in 315.7–315.68 s (25.9–26.0 tok/s). Both report 1,998,752/2,110,464 cached tokens (94.71%) and zero history recompute, but the repeated history setup explicitly reports `rows_resident=0` and only 262,144/524,288 history warmup tokens cached. Against E064b Warm at 1,139.4 tok/s and 99.98% cache coverage, these are valid negative c32 Warm results, not matched acceptance. Evidence: `evidence/m01-session-c32-16k-warm-rowbudget-r1.json`, `evidence/m01-session-c32-16k-warm-rowbudget-r2.json`.
- E064b-shaped 16K/50% c32 four-turn Rotate also completed: 128/128 requests, 8,192 generated tokens in 517.67 s (15.8 tok/s), 2,061,173/2,235,196 cached tokens (92.21%), zero client-ledger history recomputation. Its setup likewise says `rows_resident=0` and 262,144/524,288 cached history tokens. E064b Rotate is 382.8 tok/s and 97.20% cache coverage, so this is a valid negative comparison and not acceptance. Evidence: `evidence/m01-session-c32-16k-rotate-rowbudget-r1.json`.
- E064b-shaped b32 Graph Decode with 16K/50% context, history concurrency 4 and `--max-mamba-cache-size=2048` completed twice: both runs report 32/32 rows, each cached exactly 16,384/16,385 prompt tokens, zero history recomputation, 8,192 generated tokens in 18.71 s = 437.8 tok/s, and 99.99% aggregate cache coverage. History setup itself reports `rows_resident=0` and only 458,752/524,288 cached tokens on its final pass; the independent Decode-phase per-row cache telemetry confirms the full prompt is resident/hit at measurement time. Throughput repeats exactly, but remains 2.82x slower than E064b's 1,235.6 tok/s; this is a reliable negative performance comparison, not acceptance. Evidence: `evidence/m01-hybrid-swa-b32-decode-rowbudget-history4-r1.json`, `evidence/m01-hybrid-swa-b32-decode-rowbudget-history4-r2.json`.

### Shared-prefix-only c32 residency control (2026-12-09)

- Added `--history-setup shared` to `tools/run_e064b_v1.py`: prewarm the common 8K prefix but do not run the per-row 8K private-history setup. This separates common-prefix cache behavior from the previous setup's private-row residency problem; it is **not** an E064b matched warm-cache workload.
- Real V100 c32/16K four-turn Warm completed 128/128 turns and closed 32/32 sessions in 688.6 s (11.9 tok/s), with 1,839,776/2,110,464 cached prompt tokens (87.17%). Rows reported 8,192-token common-prefix hits from turn 1 onward except row 0's initial seeding request; later empty-input turns hit prior session context. Client-ledger history recomputation was zero, but full private-history residency is not established. This is far below E064b Warm (1,139.4 tok/s). Evidence: `evidence/m01-session-c32-16k-warm-shared-only-r1.json`.
- The corresponding c32/16K four-turn Rotate completed 128/128 turns and closed 32/32 sessions in 889.65 s (9.2 tok/s), with 1,902,197/2,235,196 cached prompt tokens (85.10%). Client-ledger history recomputation was zero, but setup only warmed the shared prefix; it is not matched to E064b Rotate (382.8 tok/s, 97.20% cache coverage). This is a negative diagnostic control, not acceptance. Evidence: `evidence/m01-session-c32-16k-rotate-shared-only-r1.json`.
- Both runs shut down all child PIDs; GPU usage returned to 0 MiB. These controls do not resolve cache restoration, eviction/replay, resource reclamation or numerical gates.

### Matched b32 CUDA Graph Decode kernel profile (2026-12-09)

- Captured profiler traces under the same V100, b32, 16K/50%-shared request shape, CUDA Graph enabled, and eight pure `DECODE bs=32` steps. Valid traces: `evidence/profiles/e064b-b32-decode-pure-r3/` and `evidence/profiles/m01-v1-decode-pure-r3/`; earlier 403/contaminated captures are excluded.
- E064b: mean kernel-duration sum **19.595 ms/step** (157.877 ms / 8 steps), GPU busy 92.61% over trace envelope. PoC: **43.286 ms/step** (347.231 ms / 8 steps), GPU busy 96.97%. E064b operation budget attributes 76.243 ms/8 steps to `attn.tl_kernel`, 8.735 ms to shared-prefix Attention and 47.336 ms to GEMM; PoC attributes 289.593 ms to `attn.decode_kernel` (83.4%), with GEMM 47.191 ms. Thus the measured regression is chiefly Attention kernel execution, not GEMM or GPU starvation. See each `op-budget.json`.
- Current v1.0 Lean Attention path is HIP-gated and not selected on this V100. The relevant E061/E062 candidates are their opt-in SM70 TileLang FULL grouped decode and shared-prefix decode, not a mechanical legacy Triton Backend migration. E061 backend patch does not apply cleanly to the substantially different v1.0 backend; PoC has no `tilelang_fa_v100` package yet. No kernel has been ported or accepted by this profile. The isolated v1.0 source stays unchanged until an M01-scoped adapter is implemented and validated against its native Hybrid SWA pool routing.
- During one history warmup, cache telemetry showed 458,752/524,288 prompt tokens hit (65,536 recomputed); the subsequent measured Decode requests each hit 16,384/16,385 tokens and recomputed zero. This rules out Decode-phase history recomputation as the cause of the 43.3 ms/step kernel regression, but the warmup residency shortfall remains a separate cache/setup issue.
- Decode profile A/B is valid kernel evidence, not end-to-end acceptance: E064b remains 1,235.6 tok/s while the repeated PoC service Decode result is 437.8 tok/s. c32 Warm/Rotate, hit numerical contract, eviction/replay and causal resource conservation remain open; migration remains **NO-GO**.

### E061/E062 decode-kernel adapter trial (2026-12-09)

- Imported the E062 `KvStart`-ABI SM70 paged TileLang kernel factory into the isolated PoC and prototyped an opt-in FULL-layer route. The LFM3 kernel oracle passed on the actual V100: `test_paged_decode_tilelang_sm70.py -k lfm3_shape` (1 passed, 2 deselected). The first E061-era kernel copy failed because its ABI lacked `KvStart`; replaced it with E062's ABI-matching kernel before any performance run.
- First service launch failed during backend construction (`NameError: os is not defined`) and shut down cleanly; this was an implementation error, not a runtime result. After correction, CUDA Graph capture completed, but profiling the subsequent full-history workload showed **no TileLang dispatch**: eight b32 decode steps remained 43.388 ms/step and `attn.decode_kernel` remained 290.632 ms/8 steps. The service finished 32 requests at 430.9 tok/s / 99.99% measured Decode cache coverage, while the history setup itself reported only 458,752/524,288 cached tokens and `rows_resident=0`. This run does not establish adapter performance; failure to route through the fast path is a demonstrated integration defect to fix before another matched A/B.
- Narrowing history setup to four rows did not produce a valid workload: the runner still issued full b32 measured traffic, yielding 7.1 tok/s, 56.25% cached, and 229,376 recomputed history tokens. It is excluded from kernel performance comparison. Evidence retained at `evidence/m01-e061-decode-adapter-r2.json`, `...-r3.json` and corresponding profile directories; all servers terminated and GPU returned to 0 MiB.
- **437.8 tok/s baseline reproduced:** r17 at b32/16K/50%-shared, 256 output tokens, Mamba cap 2048, Level 2, Graph enabled, 99.99% request-phase cache coverage and zero history recomputation measured 428.9 tok/s. Its real replay trace has 8 `DECODE bs=32` steps at 43.323 ms/step; `attn.decode_kernel` is 289.869 ms/8 steps (83.4%), GEMM 47.261 ms, GPU busy 96.67%. r21 native-only, no experimental decode flags, repeated the same conditions at 429.4 tok/s and 43.352 ms/step. The historical 437.8 is reproduced within 2%; no 193-tok/s kernel regression exists in the matched 256-token request.
- **193-tok/s discrepancy root cause:** r14 was not workload-matched: it generated only 64 tokens/request (2,048 total vs 8,192 in the 437.8 run), despite the same prompt/cache/Graph settings. It completed at 193.0 tok/s with 99.99% cache coverage and zero history recomputation; r22 without profiling confirmed 203.2 tok/s. Per-request wall time was still ~10.1–10.6 s, while 256-token cases took ~19.0 s. Thus fixed service/request overhead and short generation horizon dominate aggregate tok/s. r14's trace still shows the unmodified native path at 43.314 ms/step; profiling is not the cause. Do not call 193 vs 437.8 a matched performance regression.
- The adapter trial's separate dispatch defect is understood: `forward_decode` resolves `enable_lean` during capture using upstream `lean_capture_policy`; for LFM3 GQA this selects the static Lean variant at b32. The experimental forward-time adapter is gated by `not enable_lean`, so it is skipped while the captured native graph is fixed. On CUDA the Lean implementation itself is HIP-gated, explaining why the replay trace remains `attn.decode_kernel`. More fundamentally, a replay cannot dynamically change Python dispatch. The trial also built/read page metadata, allocated tensors and obtained kernels inside forward, so it violates the requested capture/replay contract. Those per-forward hooks have been removed; service dispatch is restored to upstream. Use a capture-time static variant and preallocated replay metadata instead.
- **Independent Graph replay oracle:** `tools/graph_decode_oracle.py` constructs the b32/16K FP16 physical layout (32 shared-prefix pages plus 32 private pages/row, page 256, 403,968-token pool geometry), captures native grouped Attention and E061 TileLang decoders on identical Q/K/V/page table, and replays both on V100. At the 32-split schedule, native = 5.925 ms and TileLang = 3.270 ms (1.81x kernel-only); both agree with the independent FP32 reference within 5.6e-7. Upstream `lean_capture_policy` for this GQA/b32 shape is `True`; it selects the capture-time variant from batch/head signals. Its V100 Lean launch grid is 80 programs. The aligned 80-program test yielded native 7.669 ms vs TileLang 3.245 ms, with TileLang max error 3.17e-5 (~2.51e-2 relative to reference absmax). **Not accepted as a speedup:** this comparison currently reuses the grouped kernel with synthetic split metadata, and native numerical correctness failed after switching page tables on replay (max error 1.19e-3; r12 TileLang remained 5.43e-7). The discrepancy proves the direct native oracle is not yet honoring the production Lean metadata/page-table contract. The true native service Graph remains the reference; isolated TileLang correctness and its own replay trace are positive, but matched graph equivalence is unresolved. The isolated oracle currently uses a full-precision synthetic cache and separate prefabricated metadata; it does not prove production graph integration, physical shared-prefix traffic reduction, or end-to-end benefit.
- **Service E061 signal, still not accepted:** b32/16K/50%, 256-token Graph workload r19 with Lean disabled completed 8,192 tokens at 576.5 tok/s; its eight replayed steps averaged 25.001 ms and the trace contains 96 TileLang `main_kernel` launches plus 40 ordinary grouped launches. Native-only r21 completed the same request/token shape at 429.4 tok/s; its eight steps averaged 43.352 ms with 88 ordinary grouped launches. Both measured phases show 99.99% cache coverage and zero history recomputation, although both setup phases report `rows_resident=0` (r19/r21 warmed 458,752/524,288 private-history tokens). This is a strong measured TileLang dispatch/per-step performance signal, not yet an accepted matched service gain: there is no long-context service output/numerical parity oracle, and r19's capture was unusually slow, suggesting resource contention during that run. The decode-optimizations-off control r20's first boot OOM'd while another process occupied the GPU; the later r20-sequential run completed after that process exited, at 422.1 tok/s, with eight native-only steps averaging 43.368 ms (trace: `evidence/profiles/m01-e061-control-graph-r20-sequential/op-budget.json`). It had 99.99% measured cache hits, zero recomputation, and setup still warmed only 458,752/524,288 private-history tokens (`rows_resident=0`). This serial control agrees with r21's ~429 tok/s and ~43.35 ms/step, while r19's measured 25.001 ms/step still supports an E061 per-step speedup signal. The initial r20 result (388.4 tok/s) is noisy and excluded from matched aggregate comparison. Long-context service output parity and a clean TileLang-off repeat are still needed before acceptance.

- **Clean TileLang-off control r27, still not an accepted service gain:** fixed the benchmark harness so each `/flush_cache` request carries its configured admin bearer key, and now fail the run if flush does not return a success confirmation. An isolated server check verified the authorized flush path; r27 logs both setup flushes returning HTTP 200. Its matched b32/16K/50%-shared, 256-token Graph Decode completed 8,192 tokens at **430.0 tok/s**, with 99.99% measured request cache coverage and zero history recomputation. This is consistent with the native-only r20/r21 controls, not TileLang's per-step signal. Importantly, the setup still reports `rows_resident=0` (458,752/524,288 history tokens), so it is not a private-history-residency-verified performance acceptance. The aborted r24 and r26 runs encountered `/flush_cache` 401 before this fix and have no measured workload; their evidence files are explicitly marked invalid. The service output/numerical parity gate remains open.
- A previous 512-token eager diagnostic had TileLang launches but only 176.1 tok/s and ~63.6 ms/step host dispatch; it is not a long-context or Graph result. The standalone oracle now captures a TileLang graph trace with 16 `main_kernel` launches, and device-side page-table writes before replay correctly preserve TileLang output against the reference. Its first native grouped replay did not honor graph-updated page tables (max error 1.19e-3). A direct upstream Lean-kernel oracle attempt hung in the Lean persistent kernel (~3 s per launch) and timed out; r13 trace contains TileLang only and is not evidence for Lean. Need reproduce the upstream Lean invocation using exact production-owned buffers/metadata before comparing it numerically.
- E062's Hydragen shared-decode kernel has not been conducted on the v1.0 PoC because that package is absent. Separately, radix-level physical prefix sharing is now measured directly from `req_to_token` at b32/16K (one physical copy of the 8,192-token prefix; disjoint private suffixes). Cache hit rate alone was not used as a sharing claim. Migration remains NO-GO pending the kernel-scope decision, 32K residency and c32 performance.

### E061 service Graph replay: capture-safe page-table adapter (2026-12-10)

#### OBSERVED

- Isolated PoC changes are limited to `source/python/sglang/srt/layers/attention/tilelang_fa_v100/_kernels_paged_decode.py`, `source/python/sglang/srt/layers/attention/triton_backend.py`, and `source/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py`. Decode graph capture preallocates stable per-shape inputs/outputs and compiles the TileLang kernels before capture; graph-recorded metadata prep rebuilds the page table from live request-table/sequence-length tensors on every replay. Ordinary eager forwards stage their inputs before the graph-recorded hook. The previous forward-time kernel/page-table construction was not restored.
- On the actual V100, the Triton page-table builder was captured once and replayed twice after mutating request rows, request-table entries, the virtual-to-physical map, and sequence lengths. The resulting page table and lengths reflected all new values exactly. Reproducible tool: `tools/page_table_graph_smoke.py`.
- Real isolated SGLang capture required a small batch-1 test. A first full benchmark invocation at b32 attempted eight graph shapes but exceeded the 900-second invocation window during its large 16K×32 warmup; it produced no benchmark result. A separate matched run later captured all eight shapes successfully. The later b1 service captured its decode graph and logged `M01_TL_DECODE_ACTIVE rows=1 heads=16 kv_heads=4 dim=128 page=256`; a real 4-token request and a profiled 12-token request both returned successfully. The retained trace and concise attribution are under `evidence/profiles/m01-e061-tl-graph-smoke-r31/`; the trace contains 84 TileLang `main_kernel` events and 35 each of the ordinary grouped stage-1/stage-2 events. This establishes actual service graph dispatch, not E064b performance acceptance.
- Matched, sequential Lean-off, batch-1 service requests used the same fixed token IDs, greedy sampling, and 16 generated tokens. At prompt length 512, TileLang-on vs native-off generated identical IDs; selected-token Logprob max/mean absolute differences were 0.00573/0.00116, with service-reported decode throughput 151.12 vs 154.43 tok/s (end-to-end 0.240 vs 0.232 s). At prompt length 16,384, both again generated identical IDs; selected-token Logprob max/mean absolute differences were 0.00919/0.00283, with reported decode throughput 134.36 vs 102.52 tok/s (end-to-end 28.051 vs 28.102 s). These are single-request smoke observations, not stable performance estimates or an agreed Logprob-tolerance pass. Raw response artifacts and their bounded interpretation: `evidence/service-parity-r31/README.md` plus the four referenced JSON files.
- Failures fixed during this run: graph-capture preparation initially called `route(0)` although the composite KV router had no layer 0 (the first actual model layer is nonzero); the code now selects an existing routed layer and tolerates an empty local layer set. The first full graph benchmark also exposed the 8-shape startup cost; reduced-shape smoke was used for actual service dispatch. All test services were stopped and V100 usage returned to 0 MiB.

#### UNRESOLVED / NOT ACCEPTED

- The measured 16K request includes a cold prefill taking ~28 s; its total service decode-rate field is not a steady-state decode benchmark. A first matched b32/16K/50%, 256-token Graph Decode attempt (`m01-e061-tl-lean-off-b32-16k-r32`) used history concurrency 8 and failed its residency setup: 25.0 tok/s, 75.73% request cache coverage, 127,232 history tokens recomputed, `rows_resident=0`. Keep it as an invalid pure-Decode acceptance attempt, not a performance comparison. After restoring the established E064b cache setup (`history_concurrency=4`, `max_mamba_cache_size=2048`), final-source TileLang r5 completed all 8,192 tokens at **570.9 tok/s**; matched current-source native-only r6 completed at **428.2 tok/s**, a measured +33.3% in this single paired run. Both have identical 2-pass setup (458,752/524,288 cached; 65,536 new Prefill; `rows_resident=0`) and request ledgers (524,288/524,320 cached, 32 new Prefill, zero history recompute). These request-level ledgers validate the Decode working set; they do not by themselves establish backing physical residency. A subsequent 16K warm→cache-hit audit (`evidence/m01-e061-physical-state-audit-r6.json`) matched 16,384/16,385 prompt tokens with zero history recomputation; an observer after the deferred forward-stream COW copy found exact Mamba convolution-state equality (max abs delta 0.0) on three observed copies. LFM3 temporal state is empty by config. This verifies the observed recurrent-state copies, not FULL KV physical page mappings/content residency or general eviction/reuse. Artifacts `evidence/m01-e061-tl-final-b32-16k-r5.json` and `evidence/m01-e061-native-final-b32-16k-r6.json`, logs `/var/tmp/m01_e064b_v1_m01-e061-tl-final-b32-16k-r5.log` and `...native-final-b32-16k-r6.log`. Each retains 32×256 generated IDs, selected-token Logprobs, and 260 FPM spans. Actual Kineto traces under corresponding `evidence/profiles/` directories show TileLang r5: 96 `main_kernel` (mean 1.417 ms) plus 40 each grouped stage1/stage2 (0.119/0.00555 ms); native r6: zero `main_kernel` plus 88 each grouped stages. FPM reports 255 full-batch Decode steps in each run: mean GPU span 25.006 ms (TileLang) vs. 44.228 ms (native), equivalent to 1,280 vs. 724 generated tokens/s at batch 32, a **77% per-step GPU-side signal** (distinct from the 33.3% service completion-rate comparison). The traces were automatically captured on the first eight full-batch decode forwards and corroborate dispatch, though each has unrelated CPU/GPU events and no explicit stop success. Both are real full-batch CUDA Graph service runs and the cache conditions/prompt rows match. Greedy IDs match exactly for 30/32 rows (7,834/8,192 tokens); rows 23 and 27 first diverge at generated offsets 6 and 127. Before divergence, their selected-token Logprob max absolute deltas are 0.00885 and 0.01695 respectively; across all same-ID positions max/mean delta is 0.3593/0.000405, contaminated by later sequence divergence, so no global numerical-tolerance pass is claimed. Both Kineto auto-stopped at eight steps; traces were saved but harness explicit stop returned 500 (`Profiling is not in progress`). This establishes matched dispatch, cache ledger, a promising b32 performance signal, and partial output agreement, but not strict greedy parity, accepted numerical tolerance, physical residency, repeatability, or resource reclamation. Migration stays NO-GO; the two token divergences have since been reproduced and localized to near-tied top-2 candidates (see `evidence/m01-e061-b32-divergence-diagnosis.json`); the numerical source, tolerance, and profiler lifecycle remain unresolved before acceptance.
- The latest lifecycle source was exercised by real b1 CUDA Graph service requests. Initial 32-token smoke (`evidence/m01-e061-tl-final-lifecycle-b1-on.json`) captured 32 FPM spans and returned 32 IDs/Logprobs. A subsequent 64-token r2 run (`evidence/m01-e061-tl-final-lifecycle-b1-r2.json`) returned all 64 IDs/Logprobs with 99.81% measured cache coverage and zero history recomputation. Its real Kineto trace (`evidence/profiles/m01-e061-tl-final-lifecycle-b1-r2/`) contains 96 TileLang `main_kernel` events and 40 each of grouped stage-1/stage-2 events, establishing final-source service Graph dispatch in the mixed LFM3 architecture. `M01_TL_DECODE_SKIP window layer=4` is the SWA layer and does not contradict FULL-layer dispatch. r2's profiler auto-stopped after eight steps, so its explicit second stop returned 500; this race was fixed by increasing capture steps to 128. Final r3 and matched native-only r4 both explicitly started/stopped Kineto successfully, retained 64-step phase spans, generated 64 IDs/Logprobs, and used identical cache conditions (99.81% hit; 1 new token; zero history recomputation). Artifacts: `evidence/m01-e061-tl-final-lifecycle-b1-r3.json`, `evidence/m01-e061-native-final-lifecycle-b1-r4.json`; traces under their same-named profile directories. Output IDs match exactly (64/64); selected-token Logprob max/mean absolute deltas are 0.009866/0.0009403. The micro b1 measured rates were 116.4 vs 120.8 tok/s (TileLang −3.64%), not statistically stable performance evidence. Trace counts verify dispatch: r3 has 312 TileLang `main_kernel` and 130 each grouped stage1/stage2; native r4 has 0 TileLang calls and 275 each grouped stages. Both services exited cleanly, cleanup found no live workers, and `nvidia-smi` returned to 0 MiB. This closes final-source graph dispatch and bounded single-row ID parity, not an agreed numerical tolerance or matched long-context/b32 performance gate.
- c32 Warm/Rotate on the PoC completed but at 26.0 / 15.8 tok/s against E064b's 1,139.4 / 382.8 tok/s, so it remains a valid negative performance result (see the c32 section). Cache eviction with exact-key replay, request-resource reclamation and bounded capacity pressure are now closed with direct evidence; the E062 Hydragen shared-decode kernel is still absent from the v1.0 PoC, and radix-level physical prefix sharing is proven at 16K. Numerical tolerance is adjudicated only at the two captured positions. Migration remains NO-GO. Do not compare batch-1 rates to r19/r21/r27 or E064b.
- Logprob deltas are nonzero at both prompt lengths (max 0.00573 and 0.00919). Greedy IDs match, but numerical acceptance criteria have not been agreed and logits are not equivalent by exact comparison. Do not mark the numerical parity gate passed.
- r31's TileLang trace confirms dispatch only. Since then: physical prefix sharing was verified directly from `req_to_token` (270,400 physical slots for 524,352 logical, shared prefix identical, private suffixes disjoint), eviction + exact-key replay passed, resource reclamation passed, bounded 2x capacity pressure passed, and two repeat matched pairs gave 1.769x/1.764x per-step and 1.29-1.33x service gains. Still open: the E062 shared-decode kernel is not in the v1.0 PoC, 32K matched decode is blocked by private-suffix residency, c32 remains a negative performance result, and no numerical tolerance contract is agreed. Migration remains **NO-GO**.

### UNRESOLVED

- The M01 8K eviction/survival test is now proven: with a 24,576-token pool, four unique 8K prompts evicted the first prefix, its replay recomputed to the exact cold continuation, and an immediate replay hit 8,192 cached tokens again (`evidence/m01-eviction-replay-r1.json`). Row reclamation is proven separately with radix disabled (seven reuse cycles at a constant 8,448 retained tokens; abort returns usage to 0). What remains unproven is the same replay under the full 654,080-token pool and at 32K/75% shapes.
- E064b-matched four-turn c32 Warm and Rotate have no comparable accepted metrics. Warm diagnostics yielded either 25/32 first-turn rows at 265–269 s per row, or zero rows with a scheduler CPU spin under 2,048-slot and 128-slot Mamba caps. The initial Warm run consumed 3,613 s before measurement. A bounded one-turn Rotate diagnostic succeeded at 16.4 tok/s with 32/32 rows and 99.95% cached; a full four-turn Rotate run at the same 128-slot cap then ran 990.55 s, returned zero rows, and showed the same scheduler spin. The one-turn result is not comparable to E064b's four-turn 382.8 tok/s. b1/b4 controls pass but do not validate steady c32 Warm. These constraints remain unresolved, not passed.
- No E064-like 654,080-token FULL pool was attained under the v1.0 0.82 memory budget; no configuration sweep is authorized by this result. Do not increase static memory fraction or weaken safety checks to force a target.
- Hit/miss Logprob delta (~4.63e-4 input and ~5.53e-5 generated) remains without an agreed numerical contract; do not change official cache code absent a new defect reproduction.

## E061 b32/16K divergence adjudication (2026-12-11)

#### Method (real V100 production Graph replay)

- Fixed the targeted capture selector. It now binds a request in the first decode replay by `seq_len == context+1` and input token `reference_ids[0]`, then requires every subsequent replay's input token to equal the next reference token; a target is captured only when `progress == target_offset` and `seq_len == context + target_offset`. Selection no longer aborts the batch loop, so non-target rows keep their history.
- Captured the actual layer Q, O and full production K/V (through the exact `req_to_token` / TileLang page-table slots) on both datasets, at both divergence points and at two layers (`2` and `22`, the last FULL attention layer).
- Matched runs: two-pass history setup, `524,288/524,320` request-cache tokens, `32` new Prefill tokens, `0` history recompute. TileLang `SGLANG_TL_DECODE=1`; native with `--disable-decode-optimizations`.
- Independent FP32 GQA oracle recomputed Attention from the captured production K/V (no synthetic cache). Same-candidate logprob deltas taken from the earlier matched r7/r8 top-k runs.

#### OBSERVED

| layer | point | TileLang FP32 max err | TileLang / absmax | native FP32 max err | native / absmax | Q Δ | K Δ | O Δ (abs) | O Δ (ulp@absmax) |
|---|---|---|---|---|---|---|---|---|
| 2 | row 23 / offset 6 | 1.33e-4 | 5.24e-4 | 7.94e-5 | 3.13e-4 | 0 | 0 | 1.22e-4 | 0.5 |
| 2 | row 27 / offset 127 | 1.42e-4 | 6.28e-4 | 5.61e-5 | 2.48e-4 | 0 | 0 | 1.22e-4 | 1.0 |
| 22 | row 23 / offset 6 | 7.17e-5 | 4.27e-4 | 5.82e-5 | 3.46e-4 | 0.0117 | 0.0132 | 1.22e-4 | 1.0 |
| 22 | row 27 / offset 127 | 8.05e-5 | 4.63e-4 | 3.72e-5 | 2.14e-4 | 0.0156 | 0.0449 | 1.56e-4 | 1.28 |

- At layer 2 the two arms consume bit-identical Q/K/V, and each run's physical KV slot list has no duplicates and spans `seq_len`, yet the output differs by 0.5-1.0 fp16 ulp at the output absmax. At layer 22 the inputs differ only by a few fp16 ulps accumulated across earlier layers; the output difference stays at about one fp16 ulp. The attention error does not grow with depth.
- TileLang layer-22 relative error `4.3e-4–4.6e-4` is at the original E061 oracle reference `4.4e-4 of absmax`; layer-2 `5.2e-4–6.3e-4` is the same fp16 rounding band, not a different failure mode.
- Paired service outputs reproduce exactly the original divergence set: only rows 23 (first diff at generated offset 6: `1034` vs `5449`) and 27 (offset 127: `44018` vs `42811`) differ. Both offsets have native top-1/top-2 margins `0.0078` and `0`, i.e. at or below half the fp16 logprob quantum `0.015625`.
- Matched-position selected-token `|Δlogprob|` before divergence across all rows: mean `2.83e-4`, max `2.30e-2` over `7,813` positions. This is below the original E061 reference mean `2.4e-3–3.0e-3`. The flip rate here is `2/8,192 = 2.4e-4` per token versus E061's `1 flip / 576 tokens = 1.7e-3` at 16K/b8.

#### Physical FULL-pool sharing observed in the same paired runs

- The r5/r6 scheduler `Decode batch` lines report `#full token: 278,528` while 32 requests each hold 16,385 prompt tokens (`524,320` logical). `278,528 = 8,192 shared prefix + 32 x 8,192 private suffix + 32 x 256-token fresh pages`, so the 8,192-token shared prefix is allocated once, not once per request. This is pool occupancy accounting, not a page-content check.
- A one-shot observer (`M01_PHYSICAL_MAP_OUT`) recorded the live `req_to_token` slots at the first full-batch decode of an identically configured run (`evidence/m01-e061-physical-map-r62.json`: 32 rows, `seq_len` 16,386 each, 8,192 shared tokens):
  - `distinct_slots_all_rows = 270,400` against `524,352` logical slots, exactly `8,192 + 32 x 8,194`.
  - `shared_prefix_physically_equal = true`: every row's first 8,192 token slots are the same physical slots (first values `256..263`).
  - `private_suffix_pairwise_disjoint = true`; each row has 8,194 distinct private slots.
  This is a direct page-identity check, not just occupancy: the shared prefix is physically one copy, and each request's suffix is its own pages. It establishes cache/radix physical prefix sharing for this b32/16K/50% case. It is not the E062 Hydragen shared-decode kernel (not present in the v1.0 PoC) and does not by itself prove eviction/reuse after release.

#### Matched performance repeatability (b32/16K/50%, 256 output tokens)

| pair | TileLang tok/s | native tok/s | service speedup | TileLang ms/step | native ms/step | per-step speedup |
|---|---|---|---|---|---|---|
| r5 / r6 | 570.9 | 428.2 | 1.333x | 25.006 | 44.228 | 1.769x |
| r60 / r61 | 518.8 | 403.5 | 1.286x | 25.153 | 44.368 | 1.764x |

- Two independent paired runs now agree on the GPU-side signal to 0.3% (1.769x vs 1.764x) and on a service completion gain of 1.29-1.33x. Both request ledgers are identical (`524,288/524,320` cached, `32` new Prefill, `0` history recompute).
- Dispatch is confirmed in both traces: r60 has 2,520 `attn.tl_kernel` events (12 per step over 210 full-batch steps); r61 has zero TileLang events and 2,519 native `attn.decode_kernel` events over 229 steps.
- Profiler lifecycle: setting `--profile-steps 300` (above the 255 measured decode steps) avoids auto-stop; both r60 and r61 explicitly stopped profiling with HTTP 200. This resolves the earlier auto-stop/HTTP 500 caveat for these runs.
- The two pairs differ by ~9% in absolute service rate, so the throughput number is not quoted as a fixed expectation; the repeated per-step ratio and the direction/size of the completion gain are the repeatable results. This does not cover 32K, c32 Warm/Rotate, or E062 physical-sharing kernels.

#### Capacity pressure (bounded)

- Pool 24,576 FULL tokens (holds two 8,193-token prompts; three would need 25,344), `--max-running-requests 4`; six distinct 8,193-token prompts were submitted simultaneously (49,158 prompt tokens = 2x the pool).
- All six completed normally with 8 generated tokens each and `/health_generate` still 200; wall times fell into three waves (15.8, 15.8, 31.5, 31.6, 47.3, 47.3 s), i.e. the scheduler queued and evicted instead of failing or retracting incorrectly. No error/OOM line appears in the server log.
- Evidence: `evidence/m01-capacity-pressure-r1.json`; tool `tools/capacity_pressure_check.py`. This is a behavioural capacity gate at 2x oversubscription, not a contention/throughput benchmark.

#### Incremental-Prefill (micro-Extend) attribution

- Reproduced the b32/16K/50% decode workload twice (r64 without profiler, r65 with an immediate profiler gate covering the Prefill phase). Both runs report the same five Extend forwards and the same GPU cost: 1/7/8/8/8 tokens cost 506.6/1,635.9/1,706.7/1,710.6/1,708.8 ms (r64 total **7.269 s**) and 2/8/8/8/6 tokens cost 629.2/1,709.5/1,708.8/1,708.4/1,484.7 ms (r65 total **7.240 s**). The profiled and unprofiled per-forward numbers agree within 0.2%, so CUPTI did not distort these durations.
- Trace attribution (`tools/extend_attribution.py`, trace under `evidence/profiles/m01-extend-attrib-b32-16k-r65/`): **>99% of every Extend forward is six Triton `_fwd_kernel` launches, one per FULL-attention layer.**
  - 2-sequence batch: 6 x 96.8 ms = 0.58 s.
  - 6-sequence batch: 6 x 236.6-248.4 ms = 1.45-1.49 s.
  - 8-sequence batch: 6 x 273.3-285.6 ms = 1.64-1.71 s.
  - All other kernels in the whole Prefill phase (conv/short-conv, norms, RoPE, store-KV, cutlass GEMMs, metadata) total ~1 ms per attention segment; the 32-token Extend is not GEMM- or host-bound.
- Per-layer cost scales with the number of active rows (97 -> 285 ms from 2 to 8 rows) at a fixed 16K context and grid `(rows, 16, 1)`, i.e. the kernel is not amortising the 16K KV over more queries. This is the same Triton prefill path E064c cut from 932.8 ms to 3.1 ms with the TileLang paged prefill on the root harness; the v1.0 PoC does not contain that path, so its short incremental Prefill remains at this cost.
- Evidence: `evidence/m01-extend-attrib-b32-16k-r64.json`, `evidence/m01-extend-attrib-b32-16k-r65.json`.

#### Cache eviction and exact-key replay (native decode, official cache policy)

- Deliberately small FULL pool (`--max-total-tokens 24576`, Mamba cap 128, page 256). Four distinct 8,193-token prompts each inserted a cached node, so the pool was under real pressure; no cache policy was changed.
- Round results (`evidence/m01-eviction-replay-r1.json`):
  - cold P1 `cached_tokens=0`; P2/P3/P4 all `cached_tokens=0` (unique prefixes).
  - replay of P1 after pressure: `cached_tokens=0` (evicted) and the first four greedy continuation tokens matched the cold P1 continuation exactly (`3050, 261, 3050, 261`).
  - immediate replay of P1: `cached_tokens=8192` (re-inserted and hit) with the same continuation.
- This is direct evidence for eviction, absence of stale/aliased KV values on recompute, and exact-key re-caching. It does not measure request-row reclamation after Abort/finish.

#### Request-resource reclamation (radix cache disabled)

- Booted with `--disable-radix-cache`, FULL pool 16,384 tokens, Mamba 64, page 256, `--max-running-requests 2`. Seven distinct 8,193-token prompts ran sequentially, so each request had to reuse the previous request's memory; one request already occupies 8,448 tokens of the 16,384 pool.
- All seven requests completed (`cached_tokens=0`, 8 generated tokens each, ~7.8 s wall).
- After every finished request the idle snapshot was identical: `kv_used_tokens=8,448`, `kv_available_tokens=7,936`, `token_usage=0.515625` — one request's worth, never growing across seven requests. The retained tokens are therefore the allocator's evictable pool, not an accumulating leak; the next request reuses them.
- Abort path: a streaming 8K request was aborted after its first chunk (`/abort_request` returned 200 and the stream ended). Idle then showed `kv_used_tokens=0`, and three further 8K requests completed.
- Evidence: `evidence/m01-reclamation-r1..r4.json` (r4 is the clean run with full gauges); tool `tools/reclamation_check.py`.

#### 32K residency is batch-scale dependent

- Same 2-pass b8/32K/50% warm setup, 32 decode tokens: measured requests cached **262,144/262,144** prompt tokens (100%), 8 new Prefill tokens, zero history recompute, all 8 rows. Setup reached full `cached-token: 32768` hits.
- The b32/32K run with the same flags never exceeded `cached-token: 16384` in setup and measured requests hit 0, i.e. its 32 private suffixes (32 x 16,385 tokens) were evicted while warm passes ran. Physical need at b32 is ~540,704 tokens against a 634,880 pool (85%), versus ~147k at b8 (23%), so the failure is pool pressure/eviction order at near-full occupancy rather than a general inability to retain 32K suffixes.
- 32K Extend cost at b8 mirrors the 16K attribution: 1-token Extend 976 ms, 4-token 1,619 ms, 3-token 1,421 ms, again dominated by the six FULL-layer attention launches.
- Evidence: `evidence/m01-32k-b8-residency-r66.json`.

#### 32K residency threshold (b8 / b24 / b32)

| batch | physical need vs 634,880 pool | measured cache | recompute |
|---|---|---|---|
| b8 | ~147k (23%) | **100%** (262,144/262,144) | 0 |
| b24 | ~410k (65%) | 99.8% (784,896/786,456) | 1,536 tokens |
| b32 | ~541k (85%) | **0%** (0/524,352) | 32 x 16,384 |

- b24 used the same 2-pass warm and reached full `cached-token: 32768` hits in pass 2; only 1,536 tokens (one suffix's tail) were recomputed at measurement.
- The dropout is therefore an eviction-policy cliff near 85% occupancy, not a 32K-shape or Mamba-checkpoint-cap limit: b8 and b24 retain suffixes with caps 512 and 2,048, and b32 fails with cap 2,048 while the same b32/16K case (53% occupancy) retains 99.99%.
- Evidence: `evidence/m01-32k-b8-residency-r66.json`, `evidence/m01-32k-b24-residency-r67.json`. Raising `--mem-fraction-static` to force b32 residency is not authorised and was not attempted.

#### Matched b24/32K decode pair (32K performance signal)

- b32/32K cannot be matched because of the residency cliff above, so the 32K pair was run at b24, which retains 99.7-99.8% of the prompt cache with 1,792-2,304 tokens of history recompute in each arm (0.06% asymmetry; the measured Extend phases are therefore excluded from the comparison).
- Pure full-batch decode steps from FPM (`decode_reqs=24`, `prefill_reqs=0`, 15 steps each):
  - TileLang r68: **41.46 ms/step** (r67, an independent TileLang repeat, gave 41.449 ms/step).
  - Native r69 (`--disable-decode-optimizations`): **62.85 ms/step**.
  - Per-step speedup **1.516x** at 32K. Aggregate service rate (TL 17.5 vs native 14.5 tok/s) is not the acceptance metric here because both runs are dominated by their 3.3-7.8 s Extend phases, whose recompute differs slightly.
- 32K dispatch is traced, not inferred: the b8/32K TileLang run r70 (100% cache, 262,144/262,144) captured 24 `main_kernel` events over 4 replayed steps with an explicit profiler stop 200 (`evidence/profiles/m01-e061-tl-b8-32k-trace-r70/`).
- The 16K gain is 1.769x and the 32K gain 1.516x, i.e. the benefit shrinks with context length as the kernel becomes bandwidth-bound, but remains large.
- Evidence: `evidence/m01-e061-tl-b24-32k-r68.json`, `evidence/m01-e061-native-b24-32k-r69.json`, `evidence/m01-e061-tl-b8-32k-trace-r70.json`; tool `tools/compare_e061_pairs.py --batch 24`.

#### The residency cliff is occupancy-driven, not context-length-driven

- Controlled experiment: the 16K/b32/50% workload, which retains 524,288/524,320 tokens in the 634,880 pool, was rerun with `--max-total-tokens 340000` and no other change. Physical need is ~270,400 tokens, i.e. 79% of this pool.
- Result: measured cache fell to 404,992/524,320 (77.2%) with 119,296 history tokens recomputed; 18 rows retained 16,128 tokens and 14 rows only the 8,192-token shared prefix. Same workload, same source, only the pool shrank.
- Setup pass 2 also stopped at `cached-token: 8192` instead of the full 16,384. This reproduces the b32/32K signature (suffix loss at high occupancy) at 16K, so the 32K b32 dropout is an allocator/eviction-headroom behaviour, not a 32K sizing or Mamba-cap limitation.
- Evidence: `evidence/m01-16k-b32-occ82-r71.json`; the harness now accepts `--max-total-tokens` for such occupancy-controlled experiments (no production default changed).

#### b32/32K matched run: NOT_RUN (cache residency)

- A b32/32K/50% TileLang run completed both warm passes but the measured requests then reported `#cached-token: 0` and ~989k pending prompt tokens, i.e. the 32K histories were not resident despite setup reporting shared-prefix hits. Prefilling 32 requests from scratch would take well over an hour and is not a matched E061 workload, so the run was stopped before producing a JSON result (no performance or parity claim).
- This is consistent with the earlier E064c finding that private 32K suffixes (SWA/cache component ownership) are not retained across passes. A 32K matched acceptance run is blocked on that cache-ownership decision, not on the decode kernel.

#### RULING

- The two b32/16K greedy flips are fp16/softmax-ordering noise at near ties, consistent with the original E061 contract. They are not caused by a page-table, cache, slot-mapping, or dispatch defect at the captured positions: the inputs are identical (layer 2) or a few ulps apart (layer 22), and the kernel output is within one fp16 ulp of the native kernel and within the documented oracle error band of FP32.
- This adjudicates the two observed divergence positions on the captured production states. It is not a full-vocabulary logits-equivalence claim and does not cover other prompt lengths/batches. Repeat matched performance, physical eviction/replay, resource reclamation, bounded capacity and radix-level physical prefix sharing are now separately verified; the E062 shared-decode kernel, 32K residency, c32 performance and a numerical tolerance contract are still open. Migration remains **NO-GO**.

#### Artifacts

- TileLang: `evidence/attention-captures/m01-e061-targeted-tl-r56-tl-row{23-offset6,27-offset127}.pt` (layer 2), `...-r58-layer22-tl-row{23-offset6,27-offset127}.pt` (layer 22).
- Native: `...-native-r57-native-row{23-offset6,27-offset127}.pt` (layer 2), `...-r59-layer22-native-row{23-offset6,27-offset127}.pt` (layer 22).
- Runs: `evidence/m01-e061-targeted-{tl-r56,native-r57,tl-r58,native-r59}.json`; selection logs in each run's capture directory.
- Reproducible summary with `.pt` SHA-256, FP32 errors, per-run slot integrity and run ledgers: `evidence/m01-e061-attention-oracle-summary.json`, generated by `tools/attention_capture_oracle.py`. The full 16K KV `.pt` captures remain local (ignored by git).

## 专项 Attention 迁移（2026-12-12，真实 V100）

本轮把 donor 的 TileLang Attention 实现移植进 v1.0 PoC，并在真实服务 / CUDA Graph replay 上验收。
PoC 源 `experiments/M01-v100-v100-compat/source`，分支 `e067-v1.0-v100-compat`；证据在 `evidence/`。

### 实施内容

1. **FULL Paged Prefill**（`_kernels_paged.py` + `triton_backend.py`）
   - `_paged_kernel_func` 拆为 `_paged_kernel_body`，新增 `tilelang.jit(out_idx=[], ...)` 原地变体；`get_paged_kernel(..., inplace=True)` 由调用方持有输出，直接写 `o`，无逐层回读、无历史 KV 拷贝。
   - `forward_extend` 内新增 `_m01_tl_prefill_ready` / `_m01_tl_prefill_forward`：门控 extend、causal、无 sink/score_mod/aux/custom mask、FULL owner、非窗口层、head_dim 128、FP16、host lens 可用。
   - `_m01_tl_prefill_build_ctx` 每 forward 建一次页表：复用 `build_decode_page_table`，用 `space.read_mapping()`/`read_v2p` 把 owner token id 翻译到物理页；bucket 1–32、pinned host plan；初始化时预热全部 bucket。
   - 融合 QKV 的 `q` 是 strided（行 stride 3072），先 `.contiguous()`。
2. **SWA Extend 快路径**
   - token 粒度页表（`block_size=1`）：`rail.kv_indices` 与 `rail.out_cache_loc` 用 `index_copy_` 拼接，不假设物理连续或页对齐。
   - 每 forward 一次 ctx，宽度 `window-1+chunked_prefill_size+1`；内核必须传 `sliding_window_size=window-1`，否则 query 会读到窗口外已释放槽位（实测输出完全错误）。
   - 选择依据是 r74 Trace：16K 冷 prefill 每 chunk SWA 层 Triton `_fwd_kernel` 44.4 ms，FULL 层 TL 14.8 ms。
3. **E062 共享前缀 Decode**
   - `_m01_tl_shared_build_metadata()` 在捕获区内执行：`any/cumsum/argsort/index_select` 全是固定形状 device 操作，无 host 同步；按前缀身份排序行、按 8 行组求最长公共**物理页**前缀，写 `shared_tokens/start_pages/suffix_lens`。
   - `_m01_tl_shared_forward()`：`shared_prefix_kernel`（8 请求 × GQA 头折叠）＋ E061 `main_kernel` 私有后缀（`kv_start = start_pages*page`，8 splits）＋ FP32 log2-LSE `shared_merge_kernel`，最后按 `inverse` 还原行序。复用同一页表，capture 前编译全部内核，replay 不触发 JIT 或额外同步。
   - 仅 FULL 层（6 层）进入；SWA/GDN 层保持原路径。开关 `SGLANG_TL_SHARED_DECODE`，调试比对 `SGLANG_TL_SHARED_VERIFY`（只在非 capture 路径生效）。
4. **工具**：`tools/tl_paged_prefill_oracle.py`、`tools/tl_shared_decode_oracle.py`、`tools/stream_latency_probe.py`；配对/对比复用 `tools/compare_e061_pairs.py`。

### 数值正确性

| 检查 | 参考 | 结果 |
|---|---|---|
| Prefill 原地内核（18 例：1/5/10/256/1024 token × prefix 0/300/777/4096） | FP32 | max rel **6.83e-4**（阈值 2%） |
| SWA token 粒度窗口（20 例，含 1024 token、rail 1279） | FP32（window mask） | max rel **7.14e-4** |
| 共享 Decode（0/50/75/80% 共享，8K–32K 形状） | FP32 | max rel **8.26e-4** |
| 共享 Decode 同一 KV/页表 | E061 单程内核 | max abs **3.05e-5–1.22e-4**（≤1 fp16 ulp），mean 2.4e-6–9.9e-6，约 52–56% 元素差 1 ulp |

- 服务冷 prefill：2K/8K/16K 的 greedy IDs 与原生完全一致；16K `|Δlogprob|` mean 3.7e-3 / max 9.2e-3（分块改变求和顺序）。
- 32-token 增量 workload：与原生 7,391/8,192 IDs 相同，2 行在近平分点翻转。
- Decode 双臂对照（同 seed/设置，shared vs E061-only，剔除已翻转行后）：

| 形状 | 翻转行 | mean `|Δlogprob|` | max | 翻转点证据 |
|---|---|---|---|---|
| b32/16K/50% | 4/32（7@10、19@18、20@24、27@127） | 2.29e-4 | 0.015 | 全部 top-2 相等或差半个 fp16 quantum |
| b32/16K/75% | 1/32（31@5） | 2.65e-4 | 0.168（单点） | greedy 未变；其余 <0.05 |
| b32/32K/75% | 2/32（0@1、22@12） | 2.34e-4 | 0.019 | 两处均为精确平分 |
| b8/16K/50%、8 个独立前缀 | 0/8 | 8.75e-4 | 0.013 | 无共享时仍与 E061 对齐 |

- 复跑稳定性：E061-only 两次逐位相同；shared 两次 max 5.4e-3（物理页布局不同 → 分组切分不同）。
- 16K/75% 的单个 0.168 位置 greedy 未变，且内核层差 ≤1 ulp，属下游敏感点放大；不据此建立容差合同，沿用 E061 既有合同。

### 性能恢复（matched，真实 V100）

Decode（每步 GPU 时间；native = `--disable-decode-optimizations`）：

| 形状 | native | E061 单程 | E062 共享 | E062 / native |
|---|---|---|---|---|
| b32/16K/50% | 44.228 ms（r6） | 24.900（r104） | **18.902**（r103） | 2.34x |
| b32/16K/75% | 43.888（r96） | 24.022（r106） | **14.874**（r105） | 2.95x |
| b32/32K/75% | 81.298（r98） | 40.028（r108） | **20.916**（r107） | 3.89x |
| b24/32K/50% | 62.850（r69） | **41.460**（r68） | 23.233（r123） | 2.70x |

- 服务吞吐：16K/50% 428.2 → 989.4 → **1,233.7 tok/s**；16K/75% 412.9 → 1,012.6 → **1,457.7**；32K/75% 225.9 → 672.0 → **1,102.6**；b24/32K/50% **803.1**。
- 三组正式形状均 100% 缓存（524,288/524,320、524,288/524,320、1,048,576/1,048,608），历史重算 0。

冷 Prefill（b1，16,385 token）：

| 路径 | wall | GPU |
|---|---|---|
| native（r75） | 28.195 s | 27,835 ms |
| TL FULL-only（r74） | 3.519 s | 2,765 ms |
| TL FULL+SWA（r88） | **1.378 s** | **1,077 ms**（20.5x wall / 25.8x GPU） |

- 8K：1.441 s（FULL-only）→ 0.615 s（FULL+SWA）；2K：0.398 → 0.216 s。
- b32 的 32-token 增量 Extend 合计：native 7,268.6 ms（r64）→ FULL-only 410.2 ms（r77）→ FULL+SWA **270.6 ms**（r92，26.9x）；8 行 Extend 稳定 43–50 ms。

c32 会话（E064b 参考：Warm 1,139–1,154、Rotate 429）：

| 负载 | E061+Prefill | +SWA | +E062 | 缓存 / 重算 |
|---|---|---|---|---|
| Warm | 987.0（r81） | 1,024.0（r93） | **1,284.0**（r117） | 99.98% / 0 |
| Rotate | 405.7（r82） | 606.4（r94） | **688.4**（r118） | 97.2% / 0 |

TTFT/TPOT（32 并发、32 new token，含排队）：

| 路径 | TTFT p50 / p90 | TPOT p50 / p90 | tok/s |
|---|---|---|---|
| TL 共享 16K/50%（r119） | 0.670 s / 4.081 s | 28.8 ms / 141.3 ms | 974.9 |
| TL 共享 32K/75%（r120） | 1.005 s / 6.207 s | 41.9 ms / 209.3 ms | 677.9 |
| native 16K/50%（r121） | 19.652 s / 143.81 s | 464.7 ms / 4,480 ms | 34.8 |

- Graph 内证实：r116 抓取 122 个 replay step × 6 个 FULL 层 = **732 `shared_prefix_kernel` + 732 `main_kernel` + 732 `shared_merge_kernel`**；每步前缀 1.61 ms、后缀 5.15 ms、merge 0.044 ms。

### 与 E064b 对齐

| 指标 | E064b | 本 PoC | 比值 |
|---|---|---|---|
| Decode 16K/50% ms/步 | 19.64 | 18.90 | 1.04x |
| Decode 16K/75% ms/步 | 15.50 | 14.87 | 1.04x |
| Decode 32K/75% ms/步 | 23.17 | 20.92 | 1.11x |
| c32 Warm 16K/50% | 1,139–1,154 | 1,284 | 1.11–1.13x |
| c32 Rotate 16K/50% | 429 | 688 | 1.60x |
| 16K/50% 增量 Extend 合计 | 504.7 ms（5 窗口） | 270.6 ms（5–6 窗口） | 1.87x |

### 32K 驻留裁决

- 不改通用驱逐策略、不提高内存预算。正式长上下文内核证据为 **b24/32K/50%**（99.67% 缓存、0.33% 重算、23.2 ms/步）与 **b32/32K/75%**（100% 缓存）。
- **b32/32K/50% 仅作压力记录**：物理需求约 540,704 > 池 634,880 × 预留，实测缓存 895,232/1,048,608（85.4%）、重算 153,344、45.4 tok/s；这与 r71 的占用率悬崖结论一致，属既有容量限制（E064b 自身 32K/50% 也只有 0.961 缓存），不是内核或页表缺陷。
- 物理页身份直接核对：16K/75% 去重槽位 143,424 = **12,288**（48 页共享）+ 32×4,098；32K/75% 286,784 = **24,576**（96 页）+ 32×8,194；共享前缀首槽 256..263 逐槽相同。

### 剩余差距

- b32/32K/50% 不驻留：容量/驱逐余量问题（需架构决策），本专项不解决。
- 16K/75% 单个 0.168 logprob 放大点未做逐层 FP32 归因；greedy 与 E061 一致，内核差 ≤1 ulp。
- SWA Extend 的 ctx 每 forward 重建（0.7–1.3 ms/forward），未跨 forward 复用。
- `SGLANG_TL_SHARED_VERIFY` 只能覆盖非 capture 路径；生产 replay 数值由双臂对照与内核 oracle 覆盖。
- 未建立新的数值容差合同（沿用 E061 合同）。

### 专项裁决

- **Attention 内核迁移验收通过（专项 GO）**：Prefill、SWA Extend、E061 Decode、E062 共享前缀 Decode 在真实 V100 服务与 Graph replay 上均满足既有数值合同，性能达到或超过 E064b。
- **整体生产替换仍 NO-GO**：本专项未覆盖 Scheduler/Cache 架构迁移、E066 认知执行链与全量回归；按既定边界不提前迁移。32K/50% b32 驻留缺口与数值容差合同仍需另立决策。

## Final recommendation

**基础性能迁移 GO；生产替换未验收（NO-GO）。** 2026-12-12 的真实 V100 验收表明，v1.0 PoC 的 Attention 基础性能（冷 Prefill、增量 Extend、b32 Decode、c32 Warm/Rotate、TTFT/TPOT）达到或超过 E064b，数值行为符合既有 E061 合同；缓存覆盖/驱逐重放、资源回收、容量压力与物理前缀共享均已分别验证。该 GO 仅覆盖“基础性能与 Attention 内核”范围。

保留的未验收项：b32/32K/50% 驻留缺口（容量/驱逐余量，需架构决策，不改策略）；16K/75% 单点 0.168 logprob 放大（greedy 不变、内核 ≤1 ulp）；无通用数值容差合同。生产替换仍需 Scheduler/Cache 架构迁移、E066 认知执行链与全量回归，本专项不涵盖、不提前实施。

## Bounded verdict

**Base performance migration: GO. Production replacement: NO-GO.** The accepted 1,280-token Level 2 hit and scoped compatibility patches remain valid. All previously reported performance failures (2.85x Decode regression, c32 26.0/15.8 tok/s, missing E062) are superseded by the 2026-12-12 measurements and are retained only as history. Preserve upstream cache code and Upstream First patches; do not infer production acceptance from the performance scope. Capacity limits at b32/32K/50% and the single 0.168 logprob amplification point remain recorded, not resolved by this GO.

## PoC commits

- `7c3f2bf9e6` — Remove activation and small-copy workarounds (small-copy later restored narrowly)
- `fafcefe8364562a5c3d2c1a8608d5c3a8fe26e1b` — Enable LFM3 FP16 width-7 conv on SM70
- `a273b28fe37ed11591308a0b4b1165bbca78c305` — Original SM70 small-copy fallback (removed by `7c3f2bf9e6`)
- `afb3be8349a1c41f69a829a82dc63f99e96e5e5e` — Original Torch activation fallback (removed by `7c3f2bf9e6`)

- `fadd21af80` — Retain SM70 small-copy fallback after reproduced strict-service failure

Branch `e067-v1.0-v100-compat` pushed to `origin/e067-v1.0-v100-compat`; upstream official baseline and E066 fallback remain unchanged. Additional evidence is stored under `evidence/`.
