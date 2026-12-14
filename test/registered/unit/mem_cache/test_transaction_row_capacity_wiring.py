from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache import kv_cache_configurator as configurator_module
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.mem_cache.transaction_row_capacity import TransactionRowCapacity
from sglang.srt.mem_cache.kv.state_storage import StateStorage
from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _fake_init_mamba_pool(
    self,
    mamba_size,
    mamba_spec_state_size,
    cache_params,
    mamba_layer_ids,
    device,
    enable_mamba_extra_buffer,
    **kwargs,
):
    self.state = StateStorage.empty("mamba")
    self.mamba_allocator = MambaSlotAllocator(size=mamba_size, device=device)
    self.mamba_map = {}
    self.short_conv_pool = SimpleNamespace(enabled=False)
    self.ngram_pool = SimpleNamespace(enabled=False)
    self.mamba_ckpt_pool = None


def _configurator(*, mambaish=True, transaction_quota=True):
    cfg = object.__new__(KVCacheConfigurator)
    cfg.device = "cpu"
    cfg.is_hybrid_swa = True
    cfg.is_draft_worker = False
    cfg.mambaish_config = SimpleNamespace(
        mamba2_cache_params=SimpleNamespace(layers=[])
    ) if mambaish else None
    cfg.model_config = SimpleNamespace(context_len=16, hf_config=SimpleNamespace())
    cfg.layer_info = SimpleNamespace(start_layer=0, end_layer=0)
    cfg.hybrid_gdn_config = None
    cfg.hybrid_kda_config = None
    cfg.allocate_intermediate_ssm = False
    return cfg


def _runtime_patches(transaction_quota=True):
    schedule = SimpleNamespace(
        max_mamba_cache_size=256,
        disable_overlap_schedule=True,
    )
    exec_ctx = SimpleNamespace(
        features=SimpleNamespace(enable_memory_saver=False),
        mamba=SimpleNamespace(
            enable_mamba_extra_buffer=False,
            enable_mamba_extra_buffer_lazy=False,
            enable_linear_replayssm=False,
            linear_replayssm_cache_len=16,
            enable_linear_replayssm_spec=False,
        ),
    )
    spec_ctx = SimpleNamespace(speculative_eagle_topk=None)
    memory_ctx = SimpleNamespace(enable_page_major_kv_layout=False)
    disagg_ctx = SimpleNamespace(
        disaggregation_mode="prefill", enable_pd_role_switch=False
    )
    mm_ctx = SimpleNamespace(uocr_doc_split=False)
    return (
        patch.object(configurator_module, "get_schedule", return_value=schedule),
        patch.object(configurator_module, "get_exec", return_value=exec_ctx),
        patch.object(configurator_module, "get_spec", return_value=spec_ctx),
        patch.object(configurator_module, "get_memory", return_value=memory_ctx),
        patch.object(configurator_module, "get_disagg", return_value=disagg_ctx),
        patch.object(configurator_module, "get_mm", return_value=mm_ctx),
        patch.object(
            configurator_module, "is_unlimited_ocr_v2", return_value=False
        ),
        patch.object(
            configurator_module, "get_req_to_token_headroom", return_value=0
        ),
        patch.object(
            configurator_module,
            "_pd_prefill_skips_mamba_spec_state",
            return_value=False,
        ),
        patch.object(
            configurator_module, "max_speculative_num_draft_tokens", return_value=None
        ),
        patch.object(
            configurator_module, "host_only_mamba_checkpoint", return_value=False
        ),
        patch.object(
            HybridReqToTokenPool, "_init_mamba_pool", new=_fake_init_mamba_pool
        ),
        patch.object(
            KVCacheConfigurator,
            "_micro_extend_reserved_rows",
            new=lambda self, max_running_requests: (
                max_running_requests
                if transaction_quota is True
                else int(transaction_quota)
                if transaction_quota is not False
                else 0
            ),
        ),
        patch.object(
            KVCacheConfigurator,
            "_get_mamba_layer_ids_for_req_pool",
            new=lambda self: [],
        ),
        patch.object(
            KVCacheConfigurator,
            "_get_ple_req_pool_kwargs",
            new=lambda self: {},
        ),
    )


def _build_pool(capacity, *, transaction_quota=True):
    cfg = _configurator(mambaish=True, transaction_quota=transaction_quota)
    patches = _runtime_patches(transaction_quota=transaction_quota)
    for p in patches:
        p.start()
    try:
        return cfg._build_req_to_token_pool(max_num_reqs=capacity)
    finally:
        for p in reversed(patches):
            p.stop()


def test_req_pool_logical_c_and_transaction_quota_are_counted_once():
    for capacity in (2, 8, 32):
        pool = _build_pool(capacity)
        assert isinstance(pool, HybridReqToTokenPool)
        assert pool.size == capacity
        assert pool.transaction_reserved_rows == capacity
        assert pool._alloc_size == 2 * capacity + 1
        assert pool.free_slots == list(range(1, 2 * capacity + 1))
        assert max(pool.free_slots) == 2 * capacity

        for _ in range(capacity):
            assert pool.claim_transaction_capacity()
        assert not pool.claim_transaction_capacity()
        ordinary_rows = pool.alloc_rows(capacity)
        tx_rows = pool.alloc_rows(capacity)
        assert len(ordinary_rows) == capacity
        assert len(tx_rows) == capacity
        assert max(ordinary_rows + tx_rows) == 2 * capacity
        assert pool.free_slots == []
        for _ in range(capacity):
            pool.mark_transaction_row_acquired()
        assert pool._transaction_capacity_in_use == capacity
        assert pool._transaction_rows_in_use == capacity
        assert pool.schedulable_available_size() == 0
        for _ in range(capacity):
            pool.release_transaction_capacity(row_acquired=True)
        assert pool._transaction_capacity_in_use == 0
        assert pool._transaction_rows_in_use == 0


def test_zero_transaction_quota_preserves_native_capacity():
    pool = _build_pool(4, transaction_quota=False)
    assert pool.size == 4
    assert pool.transaction_reserved_rows == 0
    assert pool._alloc_size == 5
    assert pool.free_slots == [1, 2, 3, 4]


def test_independent_c32_t8_pool_has_exactly_40_physical_rows():
    pool = _build_pool(32, transaction_quota=8)
    assert pool.size == 32
    assert pool.transaction_reserved_rows == 8
    assert pool._alloc_size == 41  # 40 usable rows + padding row
    assert pool.free_slots == list(range(1, 41))
    assert max(pool.free_slots) == 40
