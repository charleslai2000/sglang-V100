"""V100 smoke for dynamic E061 page-table inputs during CUDA Graph replay."""

import torch

from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged_decode import (
    build_decode_page_table,
)


def main():
    device = "cuda"
    page_size = 4
    req_to_token = torch.empty((2, 32), device=device, dtype=torch.int64)
    req_to_token[0] = torch.arange(32, device=device, dtype=torch.int64)
    req_to_token[1] = torch.arange(32, device=device, dtype=torch.int64) + 32
    req_indices = torch.tensor([0, 1], device=device, dtype=torch.int64)
    seq_lens = torch.tensor([8, 4], device=device, dtype=torch.int32)
    v2p = torch.arange(20, device=device, dtype=torch.int64) + 100
    page_table = torch.zeros((2, 8), device=device, dtype=torch.int32)
    seq_lens_out = torch.zeros((2,), device=device, dtype=torch.int32)

    def prepare():
        build_decode_page_table(
            req_to_token,
            req_indices,
            seq_lens,
            v2p,
            page_table,
            seq_lens_out,
            page_size,
            translated=True,
        )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        prepare()

    graph.replay()
    torch.cuda.synchronize()
    expected = torch.tensor(
        [[100, 101, 0, 0, 0, 0, 0, 0], [108, 0, 0, 0, 0, 0, 0, 0]],
        device=device,
        dtype=torch.int32,
    )
    assert torch.equal(page_table, expected), (page_table, expected)
    assert torch.equal(seq_lens_out, seq_lens), (seq_lens_out, seq_lens)

    # Change every live lookup input in place. Replay must observe the new rows,
    # physical page contents, translation table, and sequence lengths.
    req_to_token[0] += 4
    req_indices[:] = torch.tensor([1, 0], device=device, dtype=torch.int64)
    seq_lens[:] = torch.tensor([4, 8], device=device, dtype=torch.int32)
    v2p += 10
    graph.replay()
    torch.cuda.synchronize()
    expected = torch.tensor(
        [[118, 0, 0, 0, 0, 0, 0, 0], [111, 112, 0, 0, 0, 0, 0, 0]],
        device=device,
        dtype=torch.int32,
    )
    assert torch.equal(page_table, expected), (page_table, expected)
    assert torch.equal(seq_lens_out, seq_lens), (seq_lens_out, seq_lens)
    print(
        {
            "replays": 2,
            "dynamic_request_rows": True,
            "dynamic_page_contents": True,
            "dynamic_v2p": True,
            "dynamic_sequence_lengths": True,
        }
    )


if __name__ == "__main__":
    main()
