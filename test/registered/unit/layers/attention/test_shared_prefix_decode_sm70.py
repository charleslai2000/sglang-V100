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


def _pack_rows():
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

    return TritonAttnBackend._tl_shared_pack_rows


def _pack_state(rows, width):
    return {
        "order": torch.zeros(rows, dtype=torch.int32, device="cuda"),
        "inverse": torch.zeros(rows, dtype=torch.int32, device="cuda"),
        "table": torch.zeros(rows, width, dtype=torch.int32, device="cuda"),
        "seq": torch.zeros(rows, dtype=torch.int32, device="cuda"),
    }


class _FakeBackend:
    """Only the two attributes `_tl_shared_pack_rows` reads."""

    def __init__(self, pages, page_size=PAGE):
        self.device = "cuda"
        self.page_size = page_size
        self.token_to_kv_pool = type("Pool", (), {"size": pages * page_size * 8})()


def test_pack_rows_groups_one_prefix_family_per_group():
    """Round-robin families must be repacked into homogeneous 8-row groups."""
    pack = _pack_rows()
    group_shared_pages = _group_shared_pages()
    rows, width, groups = 32, 60, 4
    shared_pages, private_pages = 16, 24
    table = torch.zeros(rows, width, dtype=torch.int32, device="cuda")
    seq = torch.full((rows,), 32 * PAGE, dtype=torch.int32, device="cuda")
    family = [row % groups for row in range(rows)]
    cursor = groups * shared_pages
    for row in range(rows):
        base = family[row] * shared_pages
        table[row, :shared_pages] = torch.arange(
            base, base + shared_pages, dtype=torch.int32, device="cuda"
        )
        table[row, shared_pages : shared_pages + private_pages] = torch.arange(
            cursor, cursor + private_pages, dtype=torch.int32, device="cuda"
        )
        cursor += private_pages
        # Stale tail beyond the row's own length, as the live table has.
        table[row, shared_pages + private_pages :] = 777
    state = _pack_state(rows, width)
    backend = _FakeBackend(pages=width * 8)
    for _ in range(3):  # stable across repeats, i.e. no dependence on history
        pack(backend, state, table, seq, PAGE, groups)
        order = state["order"].tolist()
        packed_families = [family[row] for row in order]
        assert all(
            len(set(packed_families[g * 8 : (g + 1) * 8])) == 1 for g in range(groups)
        )
        assert torch.equal(torch.argsort(state["order"]), state["inverse"])
        shared = group_shared_pages(state["table"], state["seq"], groups, 8, PAGE)
        assert shared.tolist() == [shared_pages] * groups


def test_pack_rows_sends_padding_last_and_keeps_inverse():
    pack = _pack_rows()
    rows, width, groups = 16, 40, 2
    table = torch.zeros(rows, width, dtype=torch.int32, device="cuda")
    seq = torch.full((rows,), 20 * PAGE, dtype=torch.int32, device="cuda")
    # 14 live rows over two families, 2 padded rows with seq_len 1.
    for row in range(rows):
        table[row, :8] = (row % 2) * 8 + torch.arange(8, device="cuda")
        table[row, 8:] = 100 + row
    seq[14:] = 1
    state = _pack_state(rows, width)
    pack(_FakeBackend(pages=width * 8), state, table, seq, PAGE, groups)
    order = state["order"].tolist()
    assert sorted(order[14:]) == [14, 15], "padding rows must sort last"
    assert torch.equal(torch.argsort(state["order"]), state["inverse"])
    # The permutation is a bijection over the batch.
    assert sorted(order) == list(range(rows))
