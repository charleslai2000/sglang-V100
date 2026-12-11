#!/usr/bin/env python3
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
sys.path.insert(0, os.path.join(ROOT, "experiments/E064b-service-perf/tools"))
import bench

doc = json.load(open(os.path.join(os.path.dirname(__file__), "target-spec.json")))
contexts = bench.build_contexts(type("Args", (), {"ctx": 16384, "shared_frac": .5, "page": 256, "prefix_groups": 1, "batch": 32, "seed": 7, "interleave": False})())
fresh_tokens = {}
for target in doc["targets"]:
    row = int(target["row"])
    target["reference_ids"] = json.load(open(f"/var/tmp/m01-e061-reference-ids-tl.json"))[str(row)]
    target["context"] = len(contexts["history"][row]) + 1
    target["request_prefix"] = contexts["history"][row][-31:] + [
        bench.token_stream(1, seed=7 + 16384 * 7 + 1000 + row)[0]
    ]
    fresh_tokens[str(row)] = bench.token_stream(1, seed=7 + 16384 * 7 + 1000 + row)[0]
doc["fresh_tokens"] = fresh_tokens
doc["context"] = len(contexts["history"][0]) + 1
path = os.path.join(os.path.dirname(__file__), "target-spec.json")
with open(path, "w") as stream:
    json.dump(doc, stream, indent=2)
print(path)
