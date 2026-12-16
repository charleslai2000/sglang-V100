# E067 REWORK candidate review bundle — 2026-12-16

Candidate tag to be created on the final bundle commit: `e067-v1.0-v100-dynamic-c32-t8-w16-rework-candidate`. The prior `e067-v1.0-v100-dynamic-c32-t8-w16-candidate` remains unchanged and points to `57b8cc9c0f7c84be6536b7215446544ed209b2fc`.

The fixed runtime source tested by the targeted C replay is commit `6ae81b6a82c4f0ae611dd6749fc5985db8c72506`. Later commits add only the W16 report field, result report, raw experiment evidence and review bundle. Runtime and registered test source paths are byte-identical to that measured source commit.

## Net diffs

Generated with binary files and all generated evidence/review bundle paths excluded.

| Diff | Stat | SHA-256 |
| --- | --- | --- |
| [57b8 to rework candidate](rework-57b8-to-candidate.patch) | See [stat](rework-57b8-to-candidate.stat) | `990d10bc48a33cdd5ea93ad8b91eb3f92d50063df9157e5d476f31d57a20b3dc` |
| [9fd30e to rework candidate](rework-9fd30e-to-candidate.patch) | See [stat](rework-9fd30e-to-candidate.stat) | `52ec09ab43eb55578f6eae07ca31d622b5a0ca56965176346fd15aba9d5393fa` |

The 57b8 diff isolates this review's net changes. The 9fd30e diff contains the full accumulated dynamic batching implementation and this review's changes. Both stats exclude raw evidence, model outputs, and binary tensors; those are indexed separately.

## Raw evidence index

[Rework evidence SHA-256 index](../evidence/e067-rework-2026-12-16-index.json) covers all newly delivered W16, SequenceScore and targeted C run files. The concise findings and limits are in [rework report](../rework-2026-12-16.md).

E067 remains NOT ACCEPTED / production NO-GO. Two SequenceScore rows exceed the unchanged 0.02 tolerance, and the first internal model layer/KV-state divergence remains uninstrumented for architecture review.
