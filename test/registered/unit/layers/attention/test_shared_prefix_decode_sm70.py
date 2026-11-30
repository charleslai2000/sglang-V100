"""E062 shared-prefix metadata: longest common physical page prefix per group.

The grouping decision lives in `group_shared_pages`, which runs once per decode
forward outside the captured region, so it is plain torch and needs no GPU.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (7, 0),
    reason="E062 shared-prefix decode targets an NVIDIA V100",
)


def _group_shared_pages():
    from sglang.srt.layers.attention.tilelang_fa_v100._kernels_shared_decode import (
        group_shared_pages,
    )

    return group_shared_pages


PAGE = 256
GROUP_ROWS = 8


def _table(groups, group_rows, shared_pages, private_pages, device="cuda", seed=0):
    """Groups share [0, shared_pages); every row then owns private pages."""
    generator = torch.Generator(device=device).manual_seed(seed)
    rows = groups * group_rows
    width = shared_pages + private_pages
    table = torch.zeros(rows, width, dtype=torch.int32, device=device)
    cursor = groups * shared_pages
    for group in range(groups):
        base = group * shared_pages
        table[group * group_rows : (group + 1) * group_rows, :shared_pages] = (
            torch.arange(base, base + shared_pages, device=device, dtype=torch.int32)
        )
        for slot in range(group_rows):
            row = group * group_rows + slot
            order = torch.randperm(private_pages, generator=generator, device=device)
            table[row, shared_pages:] = (
                torch.arange(
                    cursor, cursor + private_pages, device=device, dtype=torch.int32
                )
                + order
            )
            cursor += private_pages
    return table


def test_group_shared_pages_finds_the_common_prefix():
    group_shared_pages = _group_shared_pages()
    table = _table(groups=4, group_rows=GROUP_ROWS, shared_pages=32, private_pages=8)
    seq = torch.full(
        (table.shape[0],), 40 * PAGE, dtype=torch.int32, device="cuda"
    )
    shared = group_shared_pages(table, seq, 4, GROUP_ROWS, PAGE)
    assert shared.tolist() == [32, 32, 32, 32]


def test_group_shared_pages_truncates_to_the_shortest_row():
    group_shared_pages = _group_shared_pages()
    table = _table(groups=1, group_rows=GROUP_ROWS, shared_pages=32, private_pages=8)
    seq = torch.full((GROUP_ROWS,), 40 * PAGE, dtype=torch.int32, device="cuda")
    # One member only covers 20 pages: the shared range cannot exceed that.
    seq[3] = 20 * PAGE
    shared = group_shared_pages(table, seq, 1, GROUP_ROWS, PAGE)
    assert shared.tolist() == [20]


def test_group_shared_pages_handles_empty_and_padded_rows():
    group_shared_pages = _group_shared_pages()
    table = _table(groups=1, group_rows=GROUP_ROWS, shared_pages=16, private_pages=4)
    seq = torch.full((GROUP_ROWS,), 20 * PAGE, dtype=torch.int32, device="cuda")
    # A graph-padded row decodes with seq_len 1 and must not force sharing to 0
    # beyond its own length: 1 token still occupies the first shared page.
    seq[0] = 1
    seq[1] = 0
    shared = group_shared_pages(table, seq, 1, GROUP_ROWS, PAGE)
    assert shared.tolist() == [0]


def test_group_shared_pages_reports_no_share_for_interleaved_rows():
    group_shared_pages = _group_shared_pages()
    pages = 12
    table = torch.arange(
        GROUP_ROWS * pages, dtype=torch.int32, device="cuda"
    ).view(GROUP_ROWS, pages)
    seq = torch.full((GROUP_ROWS,), pages * PAGE, dtype=torch.int32, device="cuda")
    shared = group_shared_pages(table, seq, 1, GROUP_ROWS, PAGE)
    assert shared.tolist() == [0]
