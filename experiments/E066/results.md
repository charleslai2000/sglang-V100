# E066 Results

## Verdict
**NOT ACCEPTED: direct ModelRunner execution is verified, Scheduler/API execution is not integrated.** The production request dispatcher does not yet route Append/Probe/SequenceScore, and formal request-result/output lifecycle has not been exercised. Do not treat the experiment harness as a serving feature.

## Execution path and implementation
- Target: LFM3 `/var/tmp/lfm3`, Tesla V100-SXM2-16GB, c1, FP16, Triton hybrid attention, page_size=1, SWA window 256, overlap/CUDA Graph off. Python `/data/t011/venv/sglang/bin/python`, Torch 2.9.1+cu128.
- Direct test path: `experiments/E066/tools/modelrunner_microextend.py` constructs standard `ForwardBatch`, invokes `ModelRunner.forward()` → `EagerRunner.execute()` → real LFM3 model forward. It deliberately bypasses Scheduler admission/dispatcher.
- Transaction resources live in `python/sglang/srt/managers/micro_extend.py`: only uncached suffix gets paired page_size=1 FULL/SWA slots; historical Req row indices are read-only; temporary row gets a private copied/translated Conv/Mamba state mapping. Commit transfers the suffix and COW state; Discard restores temporary allocator/row/state ownership. Other page sizes remain rejected.
- Harness tracks `live_token_ids` separately from `kv_committed_len`; the actual sampled argmax token is pending and is included as the first EXTEND input. After Commit or Discard it is consumed by normal DECODE before the next operation.

## Real V100 evidence
Observed in the successful direct harness run (single c1 process):

| Case | Extend prefix + new suffix | Extend logits max/mean abs error vs independent EXTEND | CandidateScore max abs error | Full-sequence score max abs error | Decode max abs error after operation |
|---|---:|---:|---:|---:|---:|
| short Discard 0 | 32 + pending + 3 | 0 / 0 | 0 | 0.0055 | 0 |
| short Discard 1 | 33 + pending + 3 | 0 / 0 | 0 | 0.0077 | 0 |
| short Commit | 34 + pending + 3 | 0 / 0 | 0 | 0.0092 | 0 |
| advance to SWA boundary | 39 + pending + 215 | 0 / 0 | 0 | 0.0464 | 0 |
| boundary Discard | 256 + pending + 5 | 0 / 0 | 0 | 0.0214 | 0 |
| boundary Commit | 257 + pending + 5 | 0 / 0 | 0 | 0.0234 | 0 |
| post-eviction Discard | 264 + pending + 3 | 0 / 0 | 0 | 0.0119 | 0 |
| post-eviction Commit | 265 + pending + 3 | 0 / 0 | 0 | 0.0177 | 0 |

- CandidateScore compares returned raw input-token logprobs from the transaction against a separate normal EXTEND with cloned live Conv state: maximum observed difference was 0. Full SequenceScore uses an independent full-sequence prefill with zero initial Conv state and compares the overlapping absolute token positions; maximum observed difference was 0.0464 (FP16 execution). This does not establish a universal tolerance for longer sequences.
- Commit and Discard were each followed by Decode consuming the actual pending sampled token. Decode logits matched a Decode from an identical cloned KV/Conv prefix exactly (max and mean error 0; argmax matched) for all eight cases.
- The harness invoked real `free_swa_out_of_window_slots()` at committed length 264; observed SWA evicted cursor 15. Both post-eviction Discard and Commit plus Decode passed the same parity checks.
- On every Discard, free FULL/SWA/Conv counts and free Req-row count returned exactly to their pre-transaction snapshots. Commit reduced available KV by the committed suffix size and transferred Conv ownership. The process exited with GPU free after runner teardown (the run logs the model-resident 10.7 GB allocation before process exit).
- Observed transaction EXTEND wall time: 49.9–161.8 ms (cold first run 161.8 ms; subsequent short cases ~50–54 ms, 215-token case ~74 ms). Decode continuation: ~42.7–95.1 ms, including first-call effects. These are single-run measurements, not an A/B performance claim.

## Outstanding acceptance gaps
- **Scheduler integration not implemented**: no operation request route, same-Req lock/serialization, `ScheduleBatch`/`GenerationBatchResult` result processing, normal formal output/stop handling or API-facing response. This is the principal unmet requirement.
- The direct harness tests one resident request with synthetic deterministic token IDs. It does not test a client-visible real conversation or normal production sampled-output pipeline.
- SequenceScore has direct full-sequence score comparison, but not a formal request-level score API or all requested score-position shapes. There is no separate CandidateScore request/API type.
- No injected model-forward exception or cancellation test has been run. Setup/release paths have rollback logic, but exceptional cleanup under actual scheduler cancellation remains unverified.
- Continuous operations in the harness span multiple Append/Probe/Resume rounds and real SWA eviction; no long-duration allocator stress or production cache insertion/retraction scenario was run.
- `nvidia-smi` reports an NVML/driver version mismatch on this host; PyTorch still sees one Tesla V100 and runs CUDA successfully. The standalone process-group teardown warns because the test harness does not destroy its process group explicitly.

## Verification and bounded conclusion
- Real V100 direct ModelRunner matrix: completed; logits, pending-token Decode continuation, CandidateScore, SequenceScore, resource snapshots, SWA eviction, Commit and Discard results are recorded above.
- Unit tests: `test/registered/unit/managers/test_micro_extend.py` — 7 passed (existing pytest `asyncio_mode` warning); `py_compile` and `git diff --check` pass after final edits.
- **Bounded conclusion:** the page_size=1 transaction primitives can execute real LFM3 EXTEND and preserve the tested c1 state through commit/discard and Decode, including one observed SWA eviction. E066 is not accepted because the Scheduler operation lifecycle and production-facing same-request Append/Probe/Resume path are still absent.
