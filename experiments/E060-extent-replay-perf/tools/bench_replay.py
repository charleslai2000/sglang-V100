"""Replay cost and equivalence harness for the extent WAL.

Builds frame streams shaped like the E059 store (19 GB data, 35.8 MB WAL:
~75k SET frames in ~7.5k batches of 10 members, group commits every few
batches, interleaved DROP_SLOT reclaims) and measures replay_records on the
legacy implementation and the current one.

Usage: bench_replay.py [--batches N] [--legacy-only|--current-only] [--out result.json]
"""

import argparse
import json
import sys
import time

import legacy_extent_metadata as legacy

sys.path.insert(0, "/data/workspace/3rdparty/sglang-V100/python")
from sglang.srt.mem_cache.storage.extent import extent_metadata as cur  # noqa: E402

EPOCH = b"\x11" * 16


def build_frames(batches=7500, members=10, entries_per_set=10, groups_per_batch=0.2,
                 drop_every=3, num_slots=312, seed=7):
    """Deterministic, WAL-order frame stream with the production mix."""
    import random

    rng = random.Random(seed)
    frames = []
    seq = 1
    group_period = max(1, int(1 / groups_per_batch)) if groups_per_batch else 0
    key_counter = 0
    slot_gen = [0] * num_slots
    for b in range(batches):
        gid = (
            (EPOCH, b // group_period + 1)
            if group_period
            else (b"\x00" * 16, 0)
        )
        batch_id = b + 1
        for m in range(members):
            ents = []
            for _ in range(entries_per_set):
                slot = rng.randrange(0, num_slots - 8)
                ents.append(
                    cur.SetEntry(
                        storage_key=f"k{key_counter:015d}".encode("ascii"),
                        extent_id=slot,
                        offset=rng.randrange(0, 60_000_000),
                        length=4096,
                        generation=slot_gen[slot],
                        component=0,
                    )
                )
                key_counter += 1
            payload = cur.SetPayload(
                group_epoch=gid[0], group_seq=gid[1], batch_id=batch_id,
                member_index=m, member_count=members, entries=ents,
            )
            frames.append((cur.FRAME_SET, seq, cur.encode_set_payload(payload)))
            seq += 1
        frames.append(
            (cur.FRAME_BATCH_COMMIT, seq,
             cur.encode_batch_commit_payload(
                 cur.BatchCommitPayload(batch_id=batch_id, member_count=members)))
        )
        seq += 1
        group_end = group_period and (
            (b + 1) % group_period == 0 or b + 1 == batches
        )
        if group_end:
            group_batch_count = min(
                group_period, batches - (b // group_period) * group_period
            )
            frames.append(
                (cur.FRAME_GROUP_COMMIT, seq,
                 cur.encode_group_commit_payload(
                     cur.GroupCommitPayload(group_epoch=gid[0], group_seq=gid[1],
                                            member_count=group_batch_count * members * entries_per_set)))
            )
            seq += 1
        # Drop only after GROUP_COMMIT so this stream exercises accepted groups
        # and the subsequent committed-snapshot invalidation semantics, rather
        # than rejecting every group at its commit-time cardinality check.
        if drop_every and group_end:
            for _ in range(max(1, int(group_period / drop_every))):
                # Keep benchmark DROP_SLOT records outside the generated SET
                # slot range; the replay cost fixture must retain its committed
                # group snapshots after exercising the drop index path.
                slot = rng.randrange(num_slots - 8, num_slots)
                slot_gen[slot] += 1
                frames.append(
                    (cur.FRAME_DROP_SLOT, seq,
                     cur.encode_drop_slot_payload(
                         cur.DropSlotPayload(slot=slot, new_generation=slot_gen[slot])))
                )
                seq += 1
    return frames


def summarize(result):
    """Canonical, order-insensitive digest of a replay result."""
    return {
        "entries": sorted(
            [e.storage_key.hex(), e.extent_id, e.offset, e.length, e.generation,
             e.component, e.group_epoch.hex(), e.group_seq]
            for e in result.entries
        ),
        "generations": list(result.generations),
        "cursors": list(result.cursors),
        "slot_bytes": list(result.slot_bytes),
        "complete_batches": list(result.complete_batches),
        "complete_groups": [[g[0].hex(), g[1]] for g in result.complete_groups],
        "expected_fold_count": result.expected_fold_count,
        "seen_max_seq": result.seen_max_seq,
        "clear_epochs": list(result.clear_epochs),
        "dropped_tail": result.dropped_tail,
    }


def timed(fn, frames):
    started = time.perf_counter()
    out = fn(frames, None, num_slots=312)
    return out, time.perf_counter() - started


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=7500)
    ap.add_argument("--out", default=None)
    ap.add_argument("--legacy-only", action="store_true")
    ap.add_argument("--current-only", action="store_true")
    args = ap.parse_args()
    frames = build_frames(batches=args.batches)
    payload_bytes = sum(len(f[2]) for f in frames)
    report = {
        "batches": args.batches,
        "frames": len(frames),
        "wal_mb": round(payload_bytes / 1e6, 1),
    }
    legacy_digest = None
    if not args.current_only:
        old_result, legacy_s = timed(legacy.replay_records, frames)
        report["legacy_s"] = round(legacy_s, 2)
        legacy_digest = summarize(old_result)
    if not args.legacy_only:
        result, cur_s = timed(cur.replay_records, frames)
        report["current_s"] = round(cur_s, 2)
        cur_digest = summarize(result)
        if legacy_digest is not None:
            report["identical"] = legacy_digest == cur_digest
            if legacy_digest != cur_digest:
                for key in legacy_digest:
                    if legacy_digest[key] != cur_digest[key]:
                        report[f"diff_{key}"] = [legacy_digest[key], cur_digest[key]]
    print(json.dumps(report, default=str), flush=True)
    if args.out:
        with open(args.out, "w") as output:
            json.dump({"report": report, "frames": len(frames)}, output, indent=1)


if __name__ == "__main__":
    main()
