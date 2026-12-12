# E067 — v1.0 V100 paged Micro-Extend closeout

## Scope and identity

- Formal development repository: `/data/workspace/3rdparty/sglang-1.0`, branch `e067-v1.0-v100-compat`; based on E068 accepted tag `e068-v1.0-v100-accepted`, peeled commit `2bf07b664842852883c39f9843b9ffb5642cedb3`.
- Tested envelope: Tesla V100 16 GiB, LFM3 FP16, TP=1/PP=1, page size 256, non-overlap, Radix disabled, single-request cognitive transaction route. This is experimental validation only; it does not expand E068 acceptance or authorize batch Micro-Extend.
- V100 runtime was reused without rebuild: `/var/tmp/e067-venv/py312`, `/var/tmp/e067-v29-overlay`, CUDA toolkit `/data/t011/toolkit/cuda-12.8.1`, model `/var/tmp/lfm3`.

## Commit mapping fix

`TemporaryKVReservation.commit()` now preserves allocator-produced FULL-to-SWA mapping for every slot in the committed borrowed-tail segment, including historical slots, while restoring the original snapshot only for non-committed positions in that borrowed page. Newly owned pages remain under the committed request. Discard continues restoring the pre-transaction mapping and freeing only reservation-owned pages. Abort continues to clean the reservation before native request retirement.

The focused unit test captures the borrowed-page mapping before it simulates allocator writes. It covers pre-existing historical mappings, an initially unmapped slot becoming mapped on Commit, unused slots staying zero, and the independent new page. Result: `test_micro_extend_paged_reservation.py` — **5 passed**.

## Real V100 transaction evidence

The final formal-path run used the existing page-boundary prompt and actual Forward Span `[4349,4355)`, crossing FULL-page boundary `4608` while borrowing the partial tail at physical page `4352`; it allocated owned FULL page `4608` with SWA page 1. Raw live snapshots: `/data/tmp/e067-finalformal-tx.jsonl`; server log: `/data/tmp/e067-finalformal-server.log`.

- **Commit:** before transfer committed length 4349; after transfer 4355. Of the 256 borrowed-page mapping entries, the three newly committed slots (physical indices 4605–4607) retain the allocator-computed mappings; every other historical/unused slot matches its pre-transaction value. The new owned page remains mapped (`FULL page 4608` mapping value 256). Reservation is released only after ownership transfer.
- **Discard:** committed length remains 4349. The borrowed page is restored value-for-value to its pre-transaction snapshot; mapping for exclusive FULL page 4608 is cleared to zero and only that owned page is released.
- **Abort:** before cleanup the reservation is still owned. After cleanup, borrowed mapping is restored and exclusive page mapping is zero; the reservation is marked released. Evidence records `abort_cleanup_order=reservation_cleanup_before_native_retire`. Committed length remains 4349; SDK reports abort with no completion tokens.

## Independent post-Commit Decode oracle

A real service Append committed 256 generated tokens after the 4,095-token prompt, yielding an exact 4,351-token history. The subsequent native `/generate` call replayed the exact returned prompt and committed output token IDs and produced next token `1976`. The independent E068 teacher-forcing runner recomputed the complete same history with no prefix cache. Oracle argmax also selected token `1976`; service logprob `-0.97822905`, oracle `-0.98412323`, absolute delta `0.00589418`, below the existing `0.02` tolerance. Result: `/data/tmp/e067-decode-oracle.json`; service inputs/results: `/data/tmp/e067-migrated-commit.json`, `/data/tmp/e067-decode-generate-response.json`.

## Strict BUSY and resource conservation

The final page-256 Commit/Discard/Abort candidate service was launched with `SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY=1`, running-request/tree checks and KV page invariants enabled. No Full/Window Pool Mem Leak, StateCheckError, Scheduler exception or AssertionError was found in its log. After native retirement, token/FULL/window/SWA/Mamba usage all read `0.0`; FULL/window availability returned to `790528/4096`. Service shutdown returned GPU use to `0 MiB`.

The earlier strict BUSY failure at `evidence/e067-busy-mem-check-failure.txt` remains preserved and **unclassified**. A matched ordinary page-256 chunk-prefill on both E068 accepted and candidate previously completed with strict BUSY on, but it does not reclassify that earlier cognitive-operation failure as a false positive. The accepted baseline intentionally rejects page-256 cognitive operations, so no same-operation baseline comparison exists. No check was disabled or relaxed.

## Migration and validation

- The active v1 source was moved from the old M01 path using Git's native `worktree move`; its branch/history/remote were retained. Reports, necessary evidence, runner scripts, oracles and prompts are now in this repository under `experiments/{M01-v100-v100-compat,E067-v1.0-v100-compat,E068-e066-v1-migration}/` and `experiments/prompts/`.
- `experiments/M01-v100-v100-compat/tools/run_isolated.sh` resolves the formal repository Python tree and uses the unchanged external runtime. Formal-path server startup and real transaction/decode runs succeeded.
- Reservation unit tests: **5 passed**; changed modules and migrated scripts `py_compile` passed; `git diff --check` passed. The broad invariant-checker pytest still cannot collect in this isolated environment because optional dependency `datasets` is absent; strict BUSY was validated on the real service instead.
- The old `/data/workspace/3rdparty/sglang-V100/experiments/M01-v100-v100-compat/` directory and gitlink are removed after migration verification. The old `sglang-V100` repository remains an archive/rollback baseline. No other experiment history was deleted.
- Final recorded candidate: `8e6696faa8d3650ce72a6b72af1041a307d6e9d9`. Annotated experimental tag `e067-v1.0-v100-page256-commitfix-wip` points to it; it is not an acceptance tag. Complete source diff against `e068-v1.0-v100-accepted` is `evidence/e067-final-source-vs-e068-accepted.diff.gz` (SHA-256 `e37c56e93fb074286183b5c1701a234333fcad6cac79c97485c1806233acc6f5`), with `.stat.txt` companion. Historical strict BUSY failure artifact is retained unchanged.

## Bounded conclusion

The targeted V100 evidence supports correct borrowed-tail and exclusive-page mapping behavior for the tested non-aligned span, successful post-Commit Decode parity against independent same-history teacher forcing, and strict BUSY plus idle resource conservation for the tested page-256 route. The historical BUSY failure remains unresolved; scope remains single-request experimental Micro-Extend, not production acceptance and not batched execution.
