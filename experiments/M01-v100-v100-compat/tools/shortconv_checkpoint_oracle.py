"""V100 end-to-end ShortConv checkpoint destination/source oracle."""

import torch
from unittest.mock import patch

from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    MambaAttnBackendBase,
)
from sglang.srt.layers.attention.linear.short_conv_backend import (
    ShortConvAttnBackend,
)
from sglang.srt.models.lfm3 import Lfm3ShortConv
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode


def run_case(name, lengths, prefixes, track_seqlens, mask, slots, cpu_mirrors=True):
    device = "cuda"
    bs = len(lengths)
    starts = [0]
    for n in lengths:
        starts.append(starts[-1] + n)
    tokens = starts[-1]
    batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=bs,
        input_ids=torch.zeros(tokens, dtype=torch.long, device=device),
        req_pool_indices=torch.arange(bs, dtype=torch.long, device=device),
        seq_lens=torch.tensor(
            [p + n for p, n in zip(prefixes, lengths)], device=device
        ),
        seq_lens_sum=sum(p + n for p, n in zip(prefixes, lengths)),
        out_cache_loc=torch.arange(tokens, dtype=torch.long, device=device),
        extend_start_loc=torch.tensor(starts[:-1], dtype=torch.int32, device=device),
        extend_seq_lens=torch.tensor(lengths, dtype=torch.int32, device=device),
        extend_prefix_lens=torch.tensor(prefixes, dtype=torch.int32, device=device),
        extend_seq_lens_cpu=lengths if cpu_mirrors else None,
        extend_prefix_lens_cpu=prefixes if cpu_mirrors else None,
        mamba_track_mask=torch.tensor(mask, dtype=torch.bool, device=device),
        mamba_prefill_track_mask_cpu=mask if cpu_mirrors else None,
        mamba_track_seqlens=torch.tensor(track_seqlens, device=device),
        mamba_track_seqlens_cpu=track_seqlens if cpu_mirrors else None,
        mamba_track_indices=torch.tensor(slots, dtype=torch.long, device=device),
    )
    backend = object.__new__(ShortConvAttnBackend)
    backend.device = device
    backend.needs_extend_host_mirrors = False
    backend._cache_indices_buf = None
    backend._state_ids = type("Ids", (), {"ids": staticmethod(lambda x: x)})()
    backend.req_to_token_pool = type(
        "ReqPool", (), {"get_mamba_indices": staticmethod(lambda x: x + 100)}
    )()
    backend.state_pool = None
    backend.pad_slot_id = -1
    backend.topk = 1
    backend.state_indices_list = []
    backend.query_start_loc_list = []
    backend.mamba_track_indices_buf = None
    backend.replayssm_write_pos_list = None
    backend.replayssm_force_flush_list = None
    backend._cache_indices = None
    backend._has_initial_state = None
    backend._slot_ids_cpu = None
    backend._has_prefix_cpu = None
    backend._reset_step_state = ShortConvAttnBackend._reset_step_state.__get__(backend)
    backend._refresh_cache_indices = lambda: None
    backend._track_indices_to_device = lambda values, dtype=torch.int64: torch.tensor(
        values, dtype=dtype, device=device
    )
    backend._has_cpu_prefill_track_metadata = (
        MambaAttnBackendBase._has_cpu_prefill_track_metadata
    )
    backend._init_track_conv_indices = MambaAttnBackendBase._init_track_conv_indices.__get__(
        backend
    )
    backend.conv_states_shape = (13, 512, 2048, 6)
    backend._mamba_chunk_size = 256
    backend.state_layer_cache = lambda layer_id: type(
        "LayerCache", (), {"conv": [layer_state], "temporal": None}
    )()
    backend.forward_metadata = type(
        "Metadata",
        (),
        {
            "query_start_loc": torch.tensor(starts, dtype=torch.int32, device=device),
            "track_conv_indices": None,
            "mamba_cache_indices": torch.arange(bs, device=device),
            "mamba_track_indices": batch.mamba_track_indices,
        },
    )()

    dim, window = 8, 6
    layer_state = torch.full(
        (512, dim, window), -9, dtype=torch.float16, device=device
    )
    # Reproduce the base planner's prefill source positions exactly, without
    # reshaping or fabricating destination rows.
    if cpu_mirrors:
        tracked_rows = [i for i, selected in enumerate(mask) if selected]
        row_indices = torch.tensor(tracked_rows, device=device)
        with patch(
            "sglang.srt.model_executor.forward_batch_info.mamba_cache_chunk_size",
            return_value=256,
        ):
            backend.forward_metadata.track_conv_indices = MambaAttnBackendBase._init_track_conv_indices(
                backend,
                backend.forward_metadata.query_start_loc,
                batch,
                row_indices,
            ) if tracked_rows else None
    else:
        row_indices = torch.tensor(
            [i for i, selected in enumerate(mask) if selected], device=device
        )
        backend.forward_metadata.track_conv_indices = (
            backend.forward_metadata.query_start_loc[:-1].index_select(0, row_indices)
            + torch.tensor(track_seqlens, device=device).index_select(0, row_indices)
            - torch.tensor(prefixes, device=device).index_select(0, row_indices)
        ).unsqueeze(-1) - (window)
        backend.forward_metadata.track_conv_indices = (
            backend.forward_metadata.track_conv_indices.clamp(min=0)
            + torch.arange(window, device=device)
        ).minimum(backend.forward_metadata.query_start_loc[-1] - 1)
    ShortConvAttnBackend._resolve_prefill_track_metadata(backend, batch)

    dim, window = 8, 6
    layer_state = torch.full((512, dim, window), -9, dtype=torch.float16, device=device)
    conv = Lfm3ShortConv.__new__(Lfm3ShortConv)
    conv.hidden_size_per_partition = dim
    conv.conv_kernel = window + 1
    tracked_rows = [i for i, selected in enumerate(mask) if selected]
    source = (torch.arange(tokens * 3 * dim, dtype=torch.float32, device=device).reshape(tokens, 3 * dim) % 97).to(torch.float16)
    conv._maybe_track_conv_prefill(source, layer_state, backend.conv_state_metadata(0, batch))

    positions = backend._track_conv_indices
    sources = source[positions]
    expected = (sources[..., :dim] * sources[..., 2 * dim : 3 * dim]).transpose(1, 2)
    dest = torch.tensor([slots[i] for i in tracked_rows], device=device)
    torch.testing.assert_close(backend._track_cache_indices, dest)
    torch.testing.assert_close(layer_state[dest], expected)
    for row, slot in zip(tracked_rows, slots):
        assert int(backend._track_cache_indices[tracked_rows.index(row)]) == slot
    print(name, {"tracked_rows": tracked_rows, "destinations": dest.tolist(),
                 "source_positions": positions.cpu().tolist(),
                 "checkpoint_max_error": (layer_state[dest] - expected).abs().max().item()})
    assert torch.isfinite(layer_state[dest]).all()


if __name__ == "__main__":
    print(torch.cuda.get_device_name())
    run_case("multi-row", [300, 320, 280], [0, 0, 0], [256, 256, 256], [True, True, True], [401, 402, 403])
    run_case("chunked-prefill", [128, 128, 200], [256, 384, 256], [384, 512, 384], [True, True, True], [411, 412, 413])
    run_case("cache-hit-then-extend", [300, 100], [256, 512], [512, 512], [True, False], [421, 422])
    run_case("device-mask-fallback", [300, 320], [0, 0], [256, 256], [True, True], [431, 432], cpu_mirrors=False)
    print("ALL CHECKPOINT SOURCE/DESTINATION/CONTENTS ORACLES PASS")
