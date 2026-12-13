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
- Reservation unit tests: **5 passed**; changed modules and migrated scripts `py_compile` passed; `git diff --check` passed. The broad invariant-checker pytest still cannot collect in this isolated environment because optional dependency `datasets` is absent; strict BUSY was validated on the real service instead.
- The old `/data/workspace/3rdparty/sglang-V100/experiments/M01-v100-v100-compat/` directory and gitlink are removed after migration verification. The old `sglang-V100` repository remains an archive/rollback baseline. No other experiment history was deleted.
- Final source candidate before acceptance Tag: `edcc979048d40cf896a32482ad6bf8e21acbe88e`; the after_forward same-Req oracle passed on these exact source contents. Refreshed source diff against `e068-v1.0-v100-accepted` is `evidence/e067-acceptance-source-vs-e068-accepted.diff.gz` (SHA-256 `e37c56e93fb074286183b5c1701a234333fcad6cac79c97485c1806233acc6f5`), with `.stat.txt` companion. Historical strict BUSY failure artifact is retained unchanged.

## E067 opportunistic batch progress — not accepted

A C=2/T=2 V100 run on the same FP16/page-256/non-overlap/Radix-disabled server proved the intended capacity overlap: two main Req holders remained paused with Req rows 7 and 8 plus Mamba slots 2 and 6, while two transaction RIDs held distinct Req rows 5 and 6 and transaction Mamba slots 3 and 4. Both transaction requests ran together at one completed Decode boundary.

The production `ForwardObserver.after_forward` capture (`evidence/e067-capacity2-grouped-forward.json`) records one EXTEND of batch size 2, with RIDs `e066-controller-7905d2fc04664cb9b620594d217b90da` / `e066-controller-6ef3b8f1bb9f422192607643f60bd67a`, Req rows 5/6, three tokens each, positions 12–14, and disjoint KV output locations 268–270 / 524–526. Per-row independent teacher forcing passed for all three input-token logprobs: maximum absolute delta `0.00887490`, below `0.02`; the artifact is `evidence/e067-capacity2-row-oracle.json`. Transaction ownership and result evidence is in `evidence/e067-capacity2-transactions.json` and `/data/tmp/e067-capacity2-run4/`.

After all four SDK requests returned length results with response/usage consistency, service metrics showed token/FULL/window/SWA/Mamba usage all at zero. The capacity driver now enforces these Idle values. This is one synthetic Append-pair result, not the full operation/lifecycle matrix. The four SDK operation-result mappings for the transaction requests were not independently verified against unique operation IDs in this run; no Abort/Discard/cancellation isolation, same-RID Decode resume for the batch path, Strict BUSY lifecycle matrix, paired performance comparison, or natural-load batch-size distribution is established. Therefore C=2/T=2 batching remains **NOT ACCEPTED**; no candidate tag or final review Diff is created.

## Bounded conclusion

For the one tested V100 route, real Commit mapping and same-RID resumed Decode parity passed under strict BUSY and idle conservation checks. Earlier strict BUSY failure remains unclassified and preserved. Acceptance is limited to c1, page_size=256, non-overlap, Radix disabled, single-request LFM3 FP16 experimental Micro-Extend. It does not authorize batched scheduling or expand E068's page_size=1 production acceptance.
