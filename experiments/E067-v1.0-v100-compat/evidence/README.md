# E067 experiment evidence index

This directory contains compact checked-in evidence summaries and run records. Full captures, tensors, client responses, profiler databases, and service logs remain on the V100 experiment host to avoid turning Git into a raw-data store. They have not been deleted.

## Inventory

`untracked-evidence-manifest.json` inventories every untracked file present during the owner cleanup pass, with its relative path, byte size, SHA-256, experiment category, and whether a compact summary was committed. It covers **2426 files / 1,763,211,045 bytes**. Its canonical inventory digest is `6133a12631f2b133f9ff7b0570110debfc98e7c79c22b72a4548c495c06f772b`; the exact manifest file SHA-256 is `9d31708ddd3da8a6e3b10278502e31ae470567e1a85341fb18fbdd1bf277b207`.

Compact JSON run summaries and Oracle reports were added alongside this index. Generated evidence is ignored by default; only selected compact review summaries are checked in. The remaining indexed files—including raw `.pt`, `.sqlite`, `.nsys-rep`, decode/transaction JSONL, service logs, Prometheus snapshots, per-client responses, warmups, scratch markers, and detailed per-request diagnostics—remain available at their local paths and can be integrity-checked against the manifest. Nothing was removed.

## Run families

- `candidate-correctness`: 258 files, 27,963,779 bytes in the local inventory.
- `p02-sustained`: 196 files, 165,415,808 bytes in the local inventory.
- `p03-tilelang`: 278 files, 18,797,751 bytes in the local inventory.
- `p05-b0-b1-preflight`: 24 files, 196,168,683 bytes in the local inventory.
- `p05-d2-first-divergence`: 57 files, 410,768,644 bytes in the local inventory.
- `p05-graph-preflight`: 14 files, 98,030,936 bytes in the local inventory.
- `p05-graph-tail-smoke`: 2 files, 56,599 bytes in the local inventory.
- `p05-performance-A-graph32`: 11 files, 1,411,496 bytes in the local inventory.
- `p05-performance-order1`: 20 files, 19,986,642 bytes in the local inventory.
- `p05-performance-order2`: 20 files, 19,987,258 bytes in the local inventory.
- `p05-performance-tilelang-order1`: 20 files, 19,986,839 bytes in the local inventory.
- `p05-performance-tilelang-order2`: 20 files, 19,993,778 bytes in the local inventory.
- `p05-r1-sustained`: 74 files, 61,633,777 bytes in the local inventory.
- `sequence-score-consumer`: 1432 files, 703,009,055 bytes in the local inventory.

The authoritative conclusions and historical limitations remain in `../results.md`. Summary files retain FAIL/UNKNOWN outcomes; they do not replace missing raw payloads or promote earlier non-accepted numerical evidence.
