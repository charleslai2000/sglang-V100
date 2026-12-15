# E067 candidate review diffs

These patches describe the code, tests, tools, and concise experiment record at evidence commit `9c8fc54e03`. The eventual annotated candidate tag also includes this review bundle; its only later additions are these generated review files. Generated run evidence, model/data blobs, and this review bundle are excluded from the patch contents and stat totals. Their file index remains under `evidence/` and the run IDs are recorded in `results.md`.

The final measured runtime source was recorded by experiment run `20261215T202505Z-1aa6f6d98d` at baseline commit `f0583bc6175b23eda947ca3d59c7e7591d1a3dff`. It exactly matches the final candidate for `python/sglang` and `test/registered` paths. In particular, `micro_extend_scheduler.py` has blob SHA-1 `057dc594ab3e92cb1bb51fdd002807b31d0e68ec` at both commits; the Scheduler file also matches byte-for-byte. Commits after the measured source SHA only add controlled test tools, results, and raw evidence.

## Net diffs

| Diff | Scope | Stat | SHA-256 |
| --- | --- | --- | --- |
| [c665 to candidate patch](c665-to-candidate.patch) | `c665eea9d90d114685e1dd21079036ba09127eb0` to evidence commit `9c8fc54e03`, excluding generated evidence and binary artifacts | 18 files changed, 1,737 insertions(+), 220 deletions(-) | `9931587dfa348b6fd3a519b3297f75dc8c8f0de0967e689996f6c9843c83d992` |
| [9fd30e to candidate patch](9fd30e-to-candidate.patch) | `9fd30e577b8eb518fd882f3f605df5dffc056eb4` to evidence commit `9c8fc54e03`, excluding generated evidence and binary artifacts | 30 files changed, 2,575 insertions(+), 112 deletions(-) | `720326e029a7089cf72cc3a17041eb9b2c88e61ee7f248d3f5117fc701c030d4` |

Detailed file-level stats are in the paired `.stat` files. The 9fd30e diff includes the full dynamic batching implementation and related capacity/resource wiring; it is not limited to the latest scheduler-only edits.

## Candidate evidence index

- Final A/B/C run: `evidence/dynamic-c32-t8-acceptance/20261215T202505Z-1aa6f6d98d/` — raw SDK results, matching plan templates/digests, three condition ledgers, three server logs, warmups, native metrics, and derived analysis.
- Candidate Probe/Append grouped correctness: `evidence/candidate-correctness/20261215T203345Z-correct-f1434f91/` — 8 RID outputs, 16 matched transaction rows, native forward capture, raw Decode captures/logits, teacher forcing row results, and two resumed-Decode oracle outputs. The combined row Oracle is marked false because input-span diagnostics exceed 0.02; all returned candidate score deltas remain within 0.02.
- Ready Abort: `evidence/candidate-correctness/20261215T204709Z-readyabort-ec4c8879/`.
- Pending Abort / peer recovery: `evidence/candidate-correctness/20261215T203852Z-abort-7c359bba/`.
- Single-row score-readout failure / peer isolation: `evidence/candidate-correctness/20261215T204128Z-rowfail-fda54388/`.
- Architect-identified archived B/C score samples: `evidence/e067-historical-sample-oracle.json`; the original invalid performance archive was preserved unchanged.
- Initial missing-CUDA-module and local-proxy startup failures are retained under `evidence/dynamic-c32-t8-acceptance/` with their original invalid markers and logs.

Tag `e067-v1.0-v100-dynamic-c32-t8-w16-candidate` is a review candidate only. E067 remains NOT ACCEPTED and production replacement remains NO-GO until independent white-box review resolves the reported Oracle diagnostics.
