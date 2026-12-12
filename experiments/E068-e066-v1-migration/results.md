# E068 results — E066 cognitive execution chain on SGLang v1.0

**Accepted frozen candidate.** PoC `experiments/M01-v100-v100-compat/source`,
branch `e067-v1.0-v100-compat`, commit
**`2bf07b664842852883c39f9843b9ffb5642cedb3`**, annotated tag
**`e068-v1.0-v100-accepted`**. The previous rollback commit
`f2ec9bb2438a0921ddc9692b68cf265b01cb735e` and tag
`e068-v1.0-v100-frozen` remain unchanged. User-approved acceptance exception:
the known penalty-control sample retains its original strict-test FAIL at
`0.02019310` (exceeds `0.02` by `0.00019310`); the raw result is preserved below.
The bounded E068 envelope is **ACCEPTED with this explicit exception**;
production replacement remains **NO-GO**.

## Contents

- [Environment](#environment)
- [Sampler-history follow-up](#sampler-history-follow-up)
- [What the migration reuses](#what-the-migration-reuses)
- [Code changes](#code-changes)
- [Lifecycle matrix](#lifecycle-matrix)
- [Pending window and double abort](#pending-window-and-double-abort)
- [Resource conservation](#resource-conservation)
- [Score oracle](#score-oracle)
- [Probability oracle](#probability-oracle)
- [Long-context first divergence](#long-context-first-divergence)
- [Latency](#latency)
- [Ordinary inference regression](#ordinary-inference-regression)
- [Bugs found and fixed](#bugs-found-and-fixed)
- [Limits](#limits)
- [Evidence](#evidence)

## Sampler-history follow-up

The follow-up uses `forward_batch_generation(is_verify=True)` for cognitive
forwards, leaving Probe/Score on pre-sampling logits and running the main request's
native sampler only after Append Commit. On resume, the temporary native
`SamplingBatchInfo` is seeded from consumed generated output tokens; the main
request's pending Decode token remains unconsumed and is stashed for the normal
Decode path. Commit incorporates that pending token and committed deterministic
Append IDs once, then samples terminal logits with the same request sampling
state. Discard leaves the main request and its pending token unchanged.

Runtime evidence (`/var/tmp/e068-whitebox-all-tx.jsonl`, service commit
`2bf07b6648`): an 8-token run with repeated Append IDs `[101,101]`, Probe/Discard,
then `[101,102]` completed. At every pause, commit, and discard, the set of IDs in
the native repetition accumulator exactly matched the formal consumed output
history; repeated 101 remained represented once as required by repetition
penalty semantics. The pending token persisted through Discard and was consumed
on the subsequent normal Decode. A standard 12-token service plan also completed
Append, Probe, CandidateScore, SequenceScore, and final Append with usage equal
to returned output length. Exact SDK scores were captured in
`/var/tmp/e068-whitebox-standard-committed.json`; this follow-up did not rerun the
fixed 256-token teacher-forcing comparison, so no new numeric delta is claimed.

## Final score and resource closeout

One V100 service process ran the exact 4,462-token penalty-control scenario and a
standard 4,462-token plan containing Probe, CandidateScore, SequenceScore, and
Append. The existing `e068_score_oracle.py` and native teacher-forcing reference
were reused with **only 256-token chunks** and the unchanged `0.02` tolerance.
Standard request: Probe max |Δ| `0.00910378`, CandidateScore `0.00952530`,
SequenceScore `0.01509666` — all PASS. Penalty control `[101,110,2083]` after
Append `[101,102]`: deltas `0.00847435 / 0.00226784 / 0.02019310`; the third
exceeds tolerance by `0.00019310`, so this sample is **FAIL**, unchanged from the
prior strict result. The reference path and tolerance were not changed. Exact
SDK/oracle artifacts are referenced by
`evidence/e068-final-score-resource-closeout.json` and retained under `/var/tmp`
for review.

The same service had strict `SchedulerInvariantChecker` idle/request/tree/KV-page
checks enabled. Across both requests there were 14 transaction records; every
captured pause/decision repetition-state comparison was true. No state-check,
resource-leak, byte-leak, page use-after-free/double-free, or scheduler exception
was logged. The post-scrape idle `SchedulerPoolStatsObserver`/Prometheus read
reconciled FULL (`available 789626, used 0`), SWA (`available 5129, used 0`),
Mamba (`available 8, used 0`); token, SWA and Mamba usage plus running/queue gauges
were all zero. An earlier immediate scrape while requests were completing showed
nonzero counters; the settled scrape returned to zero, consistent with metric
sampling lag rather than a leak. Service exit/GPU memory release was not used as
the resource acceptance criterion.

The user explicitly accepts the above penalty-control exception for this
bounded freeze. Its original oracle verdict remains **FAIL** in the retained
artifact; neither the fixed `0.02` tolerance nor the 256-token reference was
changed. With that disclosed exception, E068 is **ACCEPTED** for the stated
scope and candidate. The earlier focused unit run was 6 passed / 2 reservation
tests excluded for the frozen API mismatch; no lifecycle matrix was rerun.

## Environment

V100-SXM2-16GB, LFM3 FP16, one request at a time, `--page-size 1`,
`--disable-radix-cache`, `--disable-overlap-schedule`, Triton attention,
PyTorch sampling, `--mem-fraction-static 0.82`, context 36,864, greedy with the
model's `repetition_penalty=1.1` (the request's actual policy).
Recorded in `evidence/e068-config.json`.

## What the migration reuses

Reused v1.0 native mechanisms (no v0.5 request-ownership code):

- Paused ownership: `ListKind.MICRO_EXTEND` list + `move()` between
  `ListKind.DECODING`/`ListKind.MICRO_EXTEND`, registered through
  `Scheduler.request_lists()`; `AbortReq` intake reaches it through the normal
  abort path.
- Reservation: `KVStorage.acquire` for row + state, native
  `ScheduleBatch.init_new`/`prepare_for_extend`/`alloc_for_extend` for the
  suffix allocation, and `ReqKvInfo.mamba_cow_src_index` for state seeding
  (deferred COW on the forward stream, no host copy).
- Forward: `ForwardBatch.init_new` through
  `tp_worker.forward_batch_generation` under `_forward_isolation(overlap=False)`.
- Commit: suffix written into the live row, Mamba slot swapped with
  `req_index_to_mamba_index_mapping`, `kv_allocated_len`/`kv_committed_len`
  set to the span stop; the temporary row/state are released through
  `RequestRetirer`/`KVStorage`.
- Discard: `KVStorage.free_tokens` for the suffix, then state and row release.
- Results: `BatchTokenIDOutput`/`BatchStrOutput` row field → `meta_info` →
  OpenAI choice and terminating SSE chunk.

Not ported: v0.5 ownership registries, `update_running_batch` gating, output
compensation (replaced by native `sampling_params.max_new_tokens` and native
finish/release), and the cognitive `return_logprob` stream (rejected at
admission instead of emitting a misaligned stream).

## Code changes

PoC, 96 integrated lines + three new modules; this round added the oracle-input
capture and one resume fix (`f2ec9bb243` vs `5811459513`):

| file | change |
| --- | --- |
| `managers/micro_extend.py` (new, 343 lines) | cursor/span/transaction primitives, `TemporaryKVReservation` |
| `managers/micro_extend_scheduler.py` (new, 799) | pause/resume, prepare/forward, commit/discard/abort, oracle-input capture |
| `managers/cognitive_runtime.py` (new, 177) | request-level plan/phase/cancel state |
| `managers/scheduler.py` | `init_micro_extend_executor`, two `event_loop_normal` hooks, admission validation, `request_lists()` entry |
| `managers/scheduler_components/request_list.py` | `ListKind.MICRO_EXTEND` |
| `managers/io_struct.py` | tail-only `cognitive_operation` (request) and `cognitive_operation_results` (batch output) |
| `managers/tokenizer_manager.py`, `managers/detokenizer_manager.py`, `managers/scheduler_components/output_streamer.py` | contract pass-through and per-row result payload |
| `entrypoints/openai/protocol.py`, `openai/serving_chat.py`, `openai/sse_utils.py` | request field, choice field, terminating SSE frame |

Admission rejects: overlap scheduling, speculation, PP>1, `page_size != 1`,
missing recurrent state sub-pool, `return_logprob`/`top_logprobs`.

## Lifecycle matrix

`tools/run_e068_matrix.py`, 17/17 cases on the frozen commit, each asserting the
`finish_reason`, the operation results and the server health afterwards
(`evidence/e068-matrix.json`):

| case | result |
| --- | --- |
| success (5 ops, commit×2, discard×3) | `length`, 24 tokens, 5 results |
| stream | `length`, 5 results, terminating SSE frame |
| error (injected) | `abort`, 0 tokens |
| failure `prepare`/`forward`/`score_readout`/`append_commit`/`probe_discard`/`decode_resume` | `abort`, 0 tokens, reservation released |
| cancel at `decode`/`paused`/`prepare`/`forward_in_flight`/`readout`/`commit`/`discard`/`resume` | `abort`, 0 tokens, reservation released |

Token/Usage identity: `completion_tokens == len(output_ids)` and
`prompt_tokens == len(prompt)` on every completed request (11→35 minimal,
4462→4494 long prefix).

## Pending window and double abort

Hold window forced with `SGLANG_E066_HOLD_PENDING_MS=3000`
(`evidence/e068-pending-hold.json`): the pending transaction owns a real
reservation and the request does **not** decode while it is pending —
`req_output_ids_len` stays 2 and `req_kv_committed_len` stays 4463 for the
whole 3,003 ms decision delay, then commit reports 5 / 4466.

The pending/double-abort captures were taken on `5811459513`; the frozen
commit changes only the oracle-input capture and the resume multimodal entry,
and the 17-case matrix (which exercises the same paths) was re-run on the
frozen commit. Double abort (`evidence/e068-cancel-double-abort.json`): pending at 0.15 ms,
both `POST /abort_request` 200, decision `aborted` at 109 ms (before the hold
deadline), response `finish_reason=abort` with 0 tokens, temporary reservation
released, no leak or exception.

## Resource conservation

Final session (frozen commit): after the 17-case matrix the server reports
`token_usage 0.0`, `num_running_reqs 0.0`, `num_queue_reqs 0.0`, and the log
contains zero `StateCheckError`, `pool memory leak`, `AssertionError` or
`Scheduler hit an exception` lines. The scheduler invariant checker runs on
every idle transition and never fired.

Transaction evidence for the session (`evidence/e068-transactions-final.jsonl.gz`,
80 records: 39 pending, 18 discard, 17 commit, 4 failure, 2 cancelled) covers
both the acceptance run and the matrix.

## Score oracle

`tools/e068_score_oracle.py` compares the **SDK's returned** conditional
logprobs (`cognitive_operation_results[*].result`) with a teacher-forced
reference computed from the **same RID, the exact captured token ids, the same
candidates and the same positions** — never from `span_input_logprobs`.

Reference (`tools/e068_teacher_forcing.py`): the exact captured sequence is
recomputed through the native extend path in fixed chunks; the candidate
scores are the full-vocabulary log-softmax at the terminal position, the
sequence scores are the causal logprobs at the recorded absolute positions.
Structural guarantees: a plan scoring step missing from the capture or the SDK
response fails; score counts must match; targets must lie inside the supplied
sequence; a negative test with one probe candidate removed fails with
`SDK score count 1 != oracle count 2` (`evidence/e068-score-oracle-*.json`).

Long prompt (4,462 tokens, run `e068-a`); |Δ| in logprob, tolerance 2e-2 reused
unchanged, reference spread = same recompute at chunk sizes 256/512/2048:

| operation | candidates / targets | SDK value | reference | max&nbsp;\|Δ\| | ref spread |
| --- | --- | --- | --- | --- | --- |
| Probe (terminal candidate) | 104, 105 | −12.5376, −10.7524 | −12.5327, −10.7554 | **0.0049** | 0.0073 |
| CandidateScore (terminal candidate) | 104, 105 | −12.7486, −12.7398 | −12.7374, −12.7305 | **0.0112** | 0.0010 |
| SequenceScore (positions 4470, 4471 = tokens 106, 107) | 106, 107 | −24.6348, −12.4232 | −24.6215, −12.4359 | **0.0133** | 0.0168 |

Minimal prompt (12 tokens): 0.0003–0.0122, reference spread 0.0 (a single
reference chunk), all pass.

Raw-probability control (`e068-a2`, candidates `[101, 110, 2083]`, all of them
already in the request's output history): SDK −6.4552 / −11.5011 / −7.0724 vs
reference −6.4468 / −11.5034 / −7.0522. A repetition penalty (`1.1`) applied to
those tokens would shift their logprob by ≥0.09; the measured deltas are
0.0085 / 0.0023 / 0.0202, so the returned scores are the raw model
distribution, unmodified by the sampling policy or grammar. The single 0.0202
exceeds 2e-2 against the 256-token reference by 2e-4, but lies 0.0079 from the
2048-token reference (references: −7.0522 / −7.0615 / −7.0645), i.e. inside the
reference path's own variation (`evidence/e068-score-oracle-penalty.json`).

## Probability oracle

`tools/e068_oracle.py` compares each transaction's span logprobs against a
native prefill of the same token sequence and the post-decision continuation
against a native greedy decode with the request's **actual** sampling
parameters.

Long prompt, sampling aligned (`--repetition-penalty 1.1`): spans
0.0022–0.0105, and every continuation matches — `append-1` 2 tokens, `probe-1`
2, `candidate-score-1` 2, `sequence-score-1` 3, `append-2` **20/20**
(`evidence/e068-oracle-long-prompt.json`, verdict PASS).

Minimal prompt: spans 0.0033–0.0122, continuations 2–12 tokens equal
(`evidence/e068-oracle-minimal-prompt.json`).

## Long-context first divergence

The earlier report (and the earlier span-oracle continuation) showed the run
and the native reference agreeing for 15 tokens after the last commit and then
splitting. Controls on the frozen commit (`tools/e068_divergence_oracle.py`,
`evidence/e068-divergence.json`):

| control | parameter set | agreement with the run |
| --- | --- | --- |
| same incremental history, **no Probe** | identical plan minus Probe | **32/32 tokens identical** |
| native decode, **aligned** | `repetition_penalty=1.1`, top_k=1 | **20/20 identical** from the commit |
| native decode, **misaligned** (earlier oracle) | `repetition_penalty` omitted → 1.0 | 15/20, first mismatch at offset 15 |

Teacher forcing of exactly the run's token history up to the divergence
position (absolute 4489) gives the full-vocabulary distribution there:

| | argmax | run token (4222) rank | gap |
| --- | --- | --- | --- |
| raw model log-softmax | 20 (−0.0956) | 2 (−2.455) | 2.359 |
| request policy (`repetition_penalty=1.1` on its output history) | **4222 (−0.5278)** | **1** | 0.000 |

Root cause: the divergence was a **sampling-parameter difference in the
reference call**, not a Commit/Discard state error and not reuse-vs-recompute
drift. The run's request carries the model default `repetition_penalty=1.1`;
the earlier native control omitted it and therefore sampled with 1.0. With the
parameter aligned the run and native agree over the whole continuation, and the
policy-adjusted full-vocabulary argmax is exactly the run's token. The
same-history/no-Probe control being bit-identical also exonerates the Probe
discard path.

## Bugs found and fixed

1. **SWA window double free.** The private row shares the live request's prefix
   window ids read-only; the native `maybe_evict_swa` guard could release one
   shared window slot per transaction, which the live request then freed again
   (`AssertionError` in `swa.free_group_end` on a 4.4 K prompt). The transaction
   now claims every window position except the last window per sub-pool
   (`_claimed_window_cursors`, `stop - window`), so the extend's window work is
   the suffix allocation only.
2. **Resume merge with a missing multimodal entry.** `ScheduleBatch.merge_batch`
   concatenates `multimodal_inputs` without a `None` check; an extend-built
   running batch carries one entry per request while the fresh resume batch
   carried `None`, so resuming could raise (`can only concatenate list ...`) or
   later `filter_batch` an `IndexError`. The resume row now carries its own
   entry (`[req.multimodal_inputs]`, `None` for text-only).
3. **Score/divergence oracles (tooling).** `logprob_start_len=0` over a 4.4 K
   prompt OOMed the oracle (1 GiB logits buffer); the span oracle now pins the
   range and the teacher-forcing reference requests bounded logprob chunks. The
   native controls also needed the request's `repetition_penalty`.
4. **Harness/launcher.** `sglext_ids` was initialised only in the success
   branch, `/abort_request` needs the admin key, the launcher overwrote
   `SGLANG_E066_TX_EVIDENCE_FILE`, and the expected result count is now the
   plan length.

## Latency

Measured inside the scheduler, per transaction
(`evidence/e068-transactions-final.jsonl.gz`):

| case | 3-token Micro-Extend forward |
| --- | --- |
| short prefix (18 transactions) | 53.7 ms median |
| 4,462-token prefix (21 transactions) | 164.9 ms median |

Decision latency (pending → committed result, excluding the artificial hold):
0.89 ms median, 1.29 ms max.

## Ordinary inference regression

`tools/e068_native_regression.py` replays the accepted PoC greedy reference
(`experiments/M01-v100-v100-compat/evidence/sglang-greedy-reference.json`,
2 prompts × 16 tokens, temperature 0): **bit-identical** for both prompts
(`evidence/e068-native-regression.json`). No attention, kernel, model or cache
source was modified by E068; the incremental diff touches managers and the
OpenAI entrypoint only.

## Limits

- `page_size=1`, single request, non-overlap, no speculation, PP=1. The
  conclusion does not extend to paged or batched production configurations;
  paged transaction adaptation and batched scheduling are follow-up work.
- No cognitive `return_logprob`/`top_logprobs`; `final_after_output_tokens` maps
  to the native `max_new_tokens` bound.
- The transaction reuses live KV/state instead of recomputing, so its logprob
  path differs from a cold recompute by the measured 0.005–0.02 at a 4.4 K
  prefix (and by ≤0.0061 between server launches); token-level bit identity is
  not promised by design. With aligned sampling parameters the sampled stream
  is identical over the tested continuations.
- Production replacement remains NO-GO (scheduler/cache architecture, E066
  width, tolerance contract out of scope).

## Evidence

`evidence/`:

- `e068-config.json`, `e068-matrix.json`, `e068-transactions-final.jsonl.gz`
- `e068-pending-hold.json`, `e068-cancel-double-abort.json`
- `e068-score-oracle-long.json`, `e068-score-oracle-minimal.json`,
  `e068-score-oracle-penalty.json`
- `e068-oracle-long-prompt.json`, `e068-oracle-minimal-prompt.json`
- `e068-divergence.json`, `e068-native-param-controls.json`
- `e068-final-score-resource-closeout.json` (fixed 256-token score and same-run resource evidence)
- Accepted PoC candidate: `2bf07b664842852883c39f9843b9ffb5642cedb3`; annotated tag `e068-v1.0-v100-accepted`; rollback tag `e068-v1.0-v100-frozen` preserved.
- `e068-native-regression.json`, `e068-determinism.json`
- `e068-diff-v1.0.0-to-frozen.patch.gz` (+ `.stat.txt`),
  `e068-diff-07a200fdb1-to-frozen.patch.gz` (+ `.stat.txt`)
