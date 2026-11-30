"""Differential fuzz: current ``replay_records`` vs the pre-E060 implementation.

``legacy_extent_metadata.py`` is a frozen copy of ``extent_metadata.py`` at
commit 0f59bc3b34.  Random frame streams mix every frame type plus the shapes
the recovery rules care about: duplicate group commits, members after a group
marker, commits after a marker, batches whose slots are dropped, repeated
DROP_SLOT generations, CLEAR in the middle, and uncommitted/incomplete batches.

Both implementations must produce the same canonical digest: installed entries
with their slot/generation/offset/component/group identity, per-slot accounting,
declared generations, complete batches and groups, and the fold count.
"""
import argparse
import json
import os
import random
import sys

TOOLS = os.path.dirname(__file__)
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.abspath(os.path.join(TOOLS, "../../../python")))

import legacy_extent_metadata as legacy  # noqa: E402
from sglang.srt.mem_cache.storage.extent import extent_metadata as cur  # noqa: E402


def digest(result):
    return {
        "entries": sorted(
            (
                entry.storage_key,
                entry.extent_id,
                entry.offset,
                entry.length,
                entry.generation,
                entry.component,
                entry.group_epoch,
                entry.group_seq,
            )
            for entry in result.entries
        ),
        "generations": list(result.generations),
        "cursors": list(result.cursors),
        "slot_bytes": list(result.slot_bytes),
        "complete_batches": list(result.complete_batches),
        "complete_groups": [list(group) for group in result.complete_groups],
        "expected_fold_count": result.expected_fold_count,
        "seen_max_seq": result.seen_max_seq,
        "clear_epochs": list(result.clear_epochs),
    }


def stream(rng, num_slots, batch_count, epilogue):
    epoch = b"\x11" * 16
    seq = 1
    frames = []
    generations = [1] * num_slots
    members = {}
    groups = {}

    def set_frame(batch_id, member_index, member_count, group):
        nonlocal seq
        entries = []
        for _ in range(rng.randint(0, 3)):
            slot = rng.randrange(num_slots)
            offset = rng.randrange(0, 400) * 16
            entries.append(
                cur.SetEntry(
                    storage_key=f"k{seq:06d}".encode(),
                    extent_id=slot,
                    offset=offset,
                    length=16,
                    generation=generations[slot],
                    component=rng.choice([0, 1]),
                )
            )
        payload = cur.SetPayload(
            group_epoch=group[0],
            group_seq=group[1],
            batch_id=batch_id,
            member_index=member_index,
            member_count=member_count,
            entries=entries,
        )
        frames.append((cur.FRAME_SET, seq, cur.encode_set_payload(payload)))
        seq += 1
        members.setdefault(batch_id, []).append((member_index, group))

    def group_of(batch_id):
        seen = {group for _, group in members.get(batch_id, ())}
        return seen.pop() if len(seen) == 1 else (b"\x00" * 16, 0)

    batch_ids = list(range(1, batch_count + 1))
    for batch_id in batch_ids:
        if rng.random() < 0.6:
            group = (epoch, rng.randint(1, max(1, batch_count // 2)))
        else:
            group = (b"\x00" * 16, 0)
        groups.setdefault(group, []).append(batch_id)
        count = rng.randint(1, 3)
        # Mostly complete member sets (up keep accepted batches/groups common),
        # sometimes partial (incomplete batch must never fold).
        present = count if rng.random() < 0.7 else rng.randint(1, count)
        for member_index in rng.sample(range(count), present):
            set_frame(batch_id, member_index, count, group)
        if rng.random() < 0.8:
            frames.append(
                (
                    cur.FRAME_BATCH_COMMIT,
                    seq,
                    cur.encode_batch_commit_payload(
                        cur.BatchCommitPayload(batch_id, count)
                    ),
                )
            )
            seq += 1
    for group, group_batches in groups.items():
        if group == (b"\x00" * 16, 0) or rng.random() < 0.4:
            continue
        declared = sum(
            len(cur.decode_set_payload(frame[2]).entries)
            for frame in frames
            if frame[0] == cur.FRAME_SET
            and cur.decode_set_payload(frame[2]).batch_id in group_batches
        )
        if rng.random() < 0.25:
            declared += rng.choice([-1, 1])
        frames.append(
            (
                cur.FRAME_GROUP_COMMIT,
                seq,
                cur.encode_group_commit_payload(
                    cur.GroupCommitPayload(group[0], group[1], max(0, declared))
                ),
            )
        )
        seq += 1
        if rng.random() < 0.3:  # duplicate marker
            frames.append(frames[-1][:1] + (seq, frames[-1][2]))
            seq += 1
        if rng.random() < 0.2:  # a member after the marker
            batch_id = rng.choice(group_batches)
            set_frame(batch_id, 0, 3, group)
    for step in range(epilogue):
        slot = rng.randrange(num_slots)
        if rng.random() < 0.85:
            generations[slot] += rng.randint(1, 2)
            frames.append(
                (
                    cur.FRAME_DROP_SLOT,
                    seq,
                    cur.encode_drop_slot_payload(
                        cur.DropSlotPayload(slot, generations[slot])
                    ),
                )
            )
        else:
            frames.append(
                (
                    cur.FRAME_CLEAR,
                    seq,
                    cur.encode_clear_payload(rng.randrange(1, 9)),
                )
            )
        seq += 1
    if rng.random() < 0.3:  # reordered commit after everything
        batch_id = rng.choice(batch_ids)
        frames.append(
            (
                cur.FRAME_BATCH_COMMIT,
                seq,
                cur.encode_batch_commit_payload(
                    cur.BatchCommitPayload(batch_id, rng.randint(1, 3))
                ),
            )
        )
        seq += 1
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(TOOLS), "evidence/replay_diff_fuzz.json"),
    )
    args = parser.parse_args()
    rng = random.Random(args.seed)
    mismatches = []
    coverage = {
        "with_entries": 0,
        "with_complete_batches": 0,
        "with_complete_groups": 0,
        "with_multiple_generations": 0,
        "with_clear": 0,
        "with_drop": 0,
        "with_group_marker": 0,
    }
    for case in range(args.cases):
        frames = stream(rng, args.slots, args.batches, rng.randint(0, 4))
        tuples = list(frames)
        seed_state = {
            "generations": [1] * args.slots,
            "cursors": [0] * args.slots,
            "slot_bytes": [0] * args.slots,
            "checkpoint_lsn": 0,
        }
        current = digest(
            cur.replay_records(tuples, seed_state, num_slots=args.slots)
        )
        old = digest(legacy.replay_records(tuples, seed_state, num_slots=args.slots))
        frame_types = {frame[0] for frame in frames}
        coverage["with_entries"] += bool(current["entries"])
        coverage["with_complete_batches"] += bool(current["complete_batches"])
        coverage["with_complete_groups"] += bool(current["complete_groups"])
        coverage["with_multiple_generations"] += any(
            generation > 1 for generation in current["generations"]
        )
        coverage["with_clear"] += cur.FRAME_CLEAR in frame_types
        coverage["with_drop"] += cur.FRAME_DROP_SLOT in frame_types
        coverage["with_group_marker"] += cur.FRAME_GROUP_COMMIT in frame_types
        if current != old:
            mismatches.append(
                {
                    "case": case,
                    "frames": len(frames),
                    "frames_dump": [
                        [frame_type, seq, payload.hex()]
                        for frame_type, seq, payload in frames
                    ],
                    "current": current,
                    "legacy": old,
                }
            )
    report = {
        "cases": args.cases,
        "batches": args.batches,
        "slots": args.slots,
        "seed": args.seed,
        "mismatches": len(mismatches),
        "coverage": coverage,
        "first_mismatch": mismatches[0] if mismatches else None,
    }
    with open(args.out, "w") as output:
        json.dump({"report": report, "all": mismatches}, output, indent=1)
    print(json.dumps(report, indent=2))
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
