# E067 — v1.0 V100 paged Micro-Extend closeout

## Scope and identity

- Formal development repository: `/data/workspace/3rdparty/sglang-1.0`, branch `e067-v1.0-v100-compat`; based on E068 accepted tag `e068-v1.0-v100-accepted`, peeled commit `2bf07b664842852883c39f9843b9ffb5642cedb3`.
- Tested envelope: Tesla V100 16 GiB, LFM3 FP16, TP=1/PP=1, page size 256, non-overlap, Radix disabled. Single-request transaction evidence and the later C=2/T=2 batch evidence are separate validation tracks. This is experimental validation only; it does not expand E068 acceptance or authorize production replacement.
- V100 runtime was reused without rebuild: `/var/tmp/e067-venv/py312`, `/var/tmp/e067-v29-overlay`, CUDA toolkit `/data/t011/toolkit/cuda-12.8.1`, model `/var/tmp/lfm3`.

## Commit mapping fix

`TemporaryKVReservation.commit()` now preserves allocator-produced FULL-to-SWA mapping for every slot in the committed borrowed-tail segment, including historical slots, while restoring the original snapshot only for non-committed positions in that borrowed page. Newly owned pages remain under the committed request. Discard continues restoring the pre-transaction mapping and freeing only reservation-owned pages. Abort continues to clean the reservation before native request retirement.

The focused unit test captures the borrowed-page mapping before it simulates allocator writes. It covers pre-existing historical mappings, an initially unmapped slot becoming mapped on Commit, unused slots staying zero, and the independent new page. Result: `test_micro_extend_paged_reservation.py` — **5 passed**.

## Real V100 transaction evidence

The final formal-path run used the existing page-boundary prompt and actual Forward Span `[4349,4355)`, crossing FULL-page boundary `4608` while borrowing the partial tail at physical page `4352`; it allocated owned FULL page `4608` with SWA page 1. Raw live snapshots: `/data/tmp/e067-finalformal-tx.jsonl`; server log: `/data/tmp/e067-finalformal-server.log`.

- **Commit:** before transfer committed length 4349; after transfer 4355. Of the 256 borrowed-page mapping entries, the three newly committed slots (physical indices 4605–4607) retain the allocator-computed mappings; every other historical/unused slot matches its pre-transaction value. The new owned page remains mapped (`FULL page 4608` mapping value 256). Reservation is released only after ownership transfer.
- **Discard:** committed length remains 4349. The borrowed page is restored value-for-value to its pre-transaction snapshot; mapping for exclusive FULL page 4608 is cleared to zero and only that owned page is released.
- **Abort:** before cleanup the reservation is still owned. After cleanup, borrowed mapping is restored and exclusive page mapping is zero; the reservation is marked released. Evidence records `abort_cleanup_order=reservation_cleanup_before_native_retire`. Committed length remains 4349; SDK reports abort with no completion tokens.

## Same-Req resumed Decode oracle

Acceptance evidence is from one real service request/RID, not a replayed `/generate` serving request. With a 4,095-token prompt, cognitive Append ran Forward Span `[4349,4355)` and committed through 4355. The same live Req then continued normal decoding. Existing `ForwardObserver.after_forward` captured that normal Decode's raw `[1,128000]` logits, exact prompt/output token IDs, pending input token `2096`, position `4355`, and decode sequence length `4356` at `/data/tmp/e067-commit-resumed-decode-final/decode-capture.json`; SDK and transaction evidence are in the sibling `sdk-result.json` and `/data/tmp/e067-acceptance-server-tx-final.jsonl`. The capture RID equals the SDK/transaction RID.

The existing independent E068 teacher-forcing implementation recomputed the exact observer-captured 4,356-token history in 256-token chunks. Under matched greedy settings (temperature 0, top_k 1, top_p 1, repetition penalty 1.0, no logit bias/grammar), native Decode argmax and teacher-forcing argmax both selected token `1275`. Their logprob for that same token was `-2.10586166` vs `-2.10227895`, absolute delta `0.00358272` (limit `0.02`): **PASS**. Comparison artifact: `/data/tmp/e067-commit-resumed-decode-final/oracle-result.json`; captured raw logits are in the paired `.logits.pt` file. No complete-history service request was used as evidence for the transaction-resume path.

## Strict BUSY and resource conservation

The same-Req acceptance service was launched with `SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY=1`, running-request/tree checks and KV page invariants enabled. No Full/Window Pool Mem Leak, StateCheckError, Scheduler exception or AssertionError was found in `/data/tmp/e067-acceptance-server.log`. After request completion, token/FULL/window/SWA/Mamba usage all read `0.0`; FULL/window availability returned to `790528/4096` in `/data/tmp/e067-commit-resumed-decode-final/idle-metrics.prom`. The service was stopped before independent GPU teacher forcing; GPU then returned to `0 MiB`.

The earlier strict BUSY failure at `evidence/e067-busy-mem-check-failure.txt` remains preserved and **unclassified**. A matched ordinary page-256 chunk-prefill on both E068 accepted and candidate previously completed with strict BUSY on, but it does not reclassify that earlier cognitive-operation failure as a false positive. The accepted baseline intentionally rejects page-256 cognitive operations, so no same-operation baseline comparison exists. No check was disabled or relaxed.

## Migration and validation

- The active v1 source was moved from the old M01 path using Git's native `worktree move`; its branch/history/remote were retained. Reports, necessary evidence, runner scripts, oracles and prompts are now in this repository under `experiments/{M01-v100-v100-compat,E067-v1.0-v100-compat,E068-e066-v1-migration}/` and `experiments/prompts/`.
- `experiments/M01-v100-v100-compat/tools/run_isolated.sh` resolves the formal repository Python tree and uses the unchanged external runtime. Formal-path server startup and real transaction/decode runs succeeded.
- Reservation unit tests: **6 passed** (latest focused run: 16 passed, 15 subtests with capacity tests); changed modules and migrated scripts `py_compile` passed; `git diff --check` passed. The broad invariant-checker pytest still cannot collect in this isolated environment because optional dependency `datasets` is absent; strict BUSY was validated on the real service instead.
- The old `/data/workspace/3rdparty/sglang-V100/experiments/M01-v100-v100-compat/` directory and gitlink are removed after migration verification. The old `sglang-V100` repository remains an archive/rollback baseline. No other experiment history was deleted.
- Final source candidate before acceptance Tag: `edcc979048d40cf896a32482ad6bf8e21acbe88e`; the after_forward same-Req oracle passed on these exact source contents. Refreshed source diff against `e068-v1.0-v100-accepted` is `evidence/e067-acceptance-source-vs-e068-accepted.diff.gz` (SHA-256 `e37c56e93fb074286183b5c1701a234333fcad6cac79c97485c1806233acc6f5`), with `.stat.txt` companion. Historical strict BUSY failure artifact is retained unchanged.

## Opportunistic batch remediation candidate

- Scope: LFM3 FP16, V100 16 GiB, TP=1/PP=1, page_size=256, non-overlap, Radix disabled; experimental candidate only, production replacement NO-GO.
- Capacity: transaction reservation is gated; T=0 preserves the native Mamba ratio calculation, T=C solves the feasible live cap from the budget. Grid tests plus server starts record `max_running_requests=2/8/32` with `max_mamba_cache_size=4/16/64` (`evidence/e067-remediation-capacity-tests.txt`: **16 passed, 15 subtests passed**; `evidence/e067-remediation-capacity-server-config.txt`).
- Observer/Decode and Abort: observer captures only post-transaction Decode; resumed-Decode oracle delta `0.00051284` (limit `0.02`, `evidence/e067-remediation-resumed-decode-oracle.json`). Batch Abort check: grouped size-2 transaction Forward, aborted RID finish `abort` with zero tokens/results and cleanup before retire, absent from Decode captures; peer completes 24 tokens and resumed-Decode oracle delta `0.00478864`, all idle pools zero (`evidence/e067-remediation-abort-check.json`, `...peer-decode-oracle.json`).
- Performance (`evidence/e067-remediation-capacity-perf-summary.json`, raw reports `.json.gz`): synthetic 64 output tokens/request, 3 measured repeats after 1 warmup repeat; same concurrent clients/plans for B (transaction max batch 1) and C (opportunistic), A plain Decode. Median paired output TPS (A / B-sync / C-sync / B-stagger / C-stagger): c2 `54.58 / 42.52 / 47.28 / 45.17 / 47.03`; c8 `114.88 / 84.01 / 98.52 / 81.79 / 90.69`; c32 `129.39 / 95.78 / 111.09 / 94.38 / 112.74`. Forward categories report ordinary prefill vs transaction separately.
- Timing definitions: client wall includes prefill/HTTP/decode/transaction/serialization; TPOT=elapsed/(outputs-1); paired TPS=outputs/paired wall; transaction forward includes host dispatch plus `copy_done.synchronize()` and `torch.cuda.synchronize()` (not pure GPU kernel time); operation latency stops at the `after_cleanup` snapshot after reservation release, before final sampling-state release and `tx.discard()`.
- Limits: synthetic workload, not production distribution; c32 existing decode CUDA graph captures bs `[1,2,4,8]` (larger batches eager); abort check used `SGLANG_E066_HOLD_PENDING_MS=1000` (perf runs used 0); missing `datasets` still blocks broad invariant pytest collection; historical strict BUSY failure remains unclassified; E068 accepted scope unchanged. Candidate Tag: `e067-v1.0-v100-batch-candidate`; independent architect whitebox review remains pending, so opportunistic batch is not marked ACCEPTED.
