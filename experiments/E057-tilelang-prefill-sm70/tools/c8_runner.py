"""Run benchmark/hicache/bench_multiturn.py offline with fixed LFM3 payloads.

C-8's workload sampler reads ShareGPT through `datasets`, which is unreachable
on this host (no network, stub module). This runner keeps the benchmark itself
untouched: it swaps only the payload sampler for a deterministic generator over
the local LFM3 tokenizer vocabulary, seeded the same way, so ON/OFF runs of the
same command see byte-identical prompts and round structure.
"""

import argparse
import os
import runpy
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "python"))

import numpy as np  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--seed", type=int, default=42)
    known, rest = parser.parse_known_args()

    from sglang.benchmark.datasets.common import DatasetRow

    tok = AutoTokenizer.from_pretrained(known.model_path, trust_remote_code=True)
    rng = np.random.default_rng(known.seed)
    vocab = tok.vocab_size

    def sample_random_requests(
        input_len, output_len, num_prompts, range_ratio, tokenizer,
        dataset_path=None, random_sample=True, return_text=False, **_kw,
    ):
        rows = []
        for i in range(num_prompts):
            # Deterministic, non-special ids; distinct per prompt so the cache
            # sees the same prefix sharing pattern on every run.
            ids = rng.integers(100, min(vocab - 1, 60000), size=input_len, dtype=np.int64)
            ids[:8] = 1000 + i % 997
            rows.append(
                DatasetRow(
                    prompt=ids.tolist(),
                    prompt_len=input_len,
                    output_len=output_len,
                )
            )
        return rows

    # Patch every module that may have re-exported the sampler before the
    # benchmark imports it.
    import sglang.benchmark.datasets as ds_pkg
    import sglang.benchmark.datasets.random as ds_random

    ds_random.sample_random_requests = sample_random_requests
    ds_pkg.sample_random_requests = sample_random_requests

    # The benchmark needs the same model path we consumed for the tokenizer.
    sys.argv = ["bench_multiturn.py", "--model-path", known.model_path] + rest
    script = os.path.join(
        os.path.dirname(__file__), "..", "..", "..",
        "benchmark", "hicache", "bench_multiturn.py",
    )
    runpy.run_path(os.path.abspath(script), run_name="__main__")


if __name__ == "__main__":
    main()
