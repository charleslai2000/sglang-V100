"""Host FULL duplicate reclaim under write_through (bottom-up, demand-driven).

The Host pool can fill with prefixes whose device copy is still resident, so no
Full-host leaf forms and every staging restore is refused. A node that keeps its
device copy does not need its Host copy to keep the prefix alive, so the Full
host layer is reclaimable under every write policy — but only bottom-up, because
the write_through prefix invariant requires the host copy set to stay
prefix-closed (a backed-up child under a non-backed-up parent is rejected by
``sanity_check`` and breaks the contiguous L2 restore chain).

Run with:
    python3 -m pytest test/registered/unit/mem_cache/test_host_duplicate_reclaim.py -v
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import torch

from array import array

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, InsertResult
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.test_utils import CustomTestCase

FULL = ComponentType.FULL


def _cache(*, is_write_back: bool) -> UnifiedRadixCache:
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=True,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            page_size=1,
            tree_components=(FULL,),
            tree_core_backend="python",
        )
    )
    core = cache.tree_core
    core.set_hicache_enabled()
    core.is_write_back = is_write_back
    return cache


def _chain(cache, length: int):
    """Insert a linear chain of ``length`` nodes, each backed up on both tiers."""
    core = cache.tree_core
    nodes = []
    for index in range(length):
        step = core.begin_insert(
            InsertParams(
                key=RadixKey(array("q", list(range(1, index + 2)))),
                value=torch.tensor([index + 100], dtype=torch.int64),
            )
        )
        while step.result is None:
            step = core.resume_insert()
        core.end_insert()
        node = step.result.last_device_node  # node id; resolved via node_by_id
        core.commit_backup(node, torch.tensor([index + 1000]), {})
        core.mark_write_through_pending([node], node)
        core.finish_write_through([node], node)
        nodes.append(node)
    return nodes


def _drive(cache, num_tokens: int):
    """Evict through the core, draining the step like the controller does.

    This suite has no host pool, so the freed slots are collected rather than
    handed to a pool; the tree-side effect (``node.backuped``) is what is
    asserted.
    """
    result = cache.tree_core.drive_host_eviction(FULL, num_tokens)
    frees = _host_frees_of(result)
    result.device_frees.clear()
    result.host_frees.clear()
    result.cache_actions.clear()
    return frees


def _backed(core, node_ids):
    return [core.node_by_id(node_id).backuped for node_id in node_ids]


def _host_frees_of(result):
    frees = result.host_frees.get(FULL) or []
    return [int(value) for tensor in frees for value in tensor.tolist()]


def _assert_prefix_closed(testcase, cache):
    """No backed-up node may sit under a non-backed-up parent."""
    core = cache.tree_core
    root = cache.root_node
    stack = [root]
    while stack:
        node = stack.pop()
        for child in node.children.values():
            if child.backuped and not node.backuped and node is not root:
                testcase.fail(
                    f"node {child.id} still backed up under unbacked parent {node.id}"
                )
            stack.append(child)
    core.sanity_check([], [])


class TestWriteThroughHostDuplicateReclaim(CustomTestCase):
    def test_chain_is_reclaimed_bottom_up_under_write_through(self):
        cache = _cache(is_write_back=False)
        nodes = _chain(cache, 3)

        testcase = self
        self.assertEqual(len(_drive(cache, 3)), 3)
        self.assertEqual(_backed(cache.tree_core, nodes), [False] * 3)
        _assert_prefix_closed(testcase, cache)

    def test_release_order_is_deepest_first(self):
        cache = _cache(is_write_back=False)
        nodes = _chain(cache, 3)

        released = []
        for _ in range(3):
            released.extend(_drive(cache, 1))
            _assert_prefix_closed(self, cache)
        # deepest (highest slot) first, root-ward last
        self.assertEqual(released, [1002, 1001, 1000])

    def test_deep_chain_is_reclaimed_to_the_demand_in_one_call(self):
        """A 12-level chain must yield 12 K tokens, not one level per call."""
        cache = _cache(is_write_back=False)
        nodes = _chain(cache, 12)

        self.assertEqual(len(_drive(cache, 12)), 12)
        _assert_prefix_closed(self, cache)
        self.assertEqual(_backed(cache.tree_core, nodes), [False] * 12)

    def test_the_walk_stops_at_the_demand(self):
        cache = _cache(is_write_back=False)
        nodes = _chain(cache, 12)

        self.assertEqual(len(_drive(cache, 5)), 5)
        # The deepest five go first, the rest keep their host copies.
        backed = _backed(cache.tree_core, nodes)
        self.assertFalse(any(backed[7:]))
        self.assertTrue(all(backed[:7]))
        _assert_prefix_closed(self, cache)

    def test_a_locked_leaf_blocks_its_ancestors(self):
        cache = _cache(is_write_back=False)
        nodes = _chain(cache, 3)
        core = cache.tree_core
        # Pin the deepest node's Full host layer exactly as a lock hold does.
        core.node_by_id(nodes[-1]).component_data[FULL].host_lock_ref = 1

        # Its ancestor cannot go first (prefix closure) and the leaf is pinned.
        self.assertEqual(_drive(cache, 3), [])
        self.assertEqual(_backed(core, nodes), [True] * 3)
        core.sanity_check([], [])

    def test_pending_storage_write_is_not_reclaimed(self):
        cache = _cache(is_write_back=False)
        nodes = _chain(cache, 2)
        core = cache.tree_core
        core.mark_write_through_pending([nodes[-1]], nodes[-1])

        self.assertEqual(_drive(cache, 2), [])
        self.assertEqual(_backed(core, nodes), [True] * 2)

    def test_write_back_keeps_its_order_and_still_reclaims(self):
        cache = _cache(is_write_back=True)
        nodes = _chain(cache, 2)

        released = []
        for _ in range(2):
            released.extend(_drive(cache, 1))
        self.assertEqual(released, [1000, 1001])
        self.assertEqual(_backed(cache.tree_core, nodes), [False] * 2)

    def test_skip_env_disables_reclaim(self):
        cache = _cache(is_write_back=False)
        nodes = _chain(cache, 2)
        with envs.SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM.override(True):
            self.assertEqual(_drive(cache, 2), [])
        self.assertEqual(_backed(cache.tree_core, nodes), [True] * 2)

        with envs.SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM.override(False):
            self.assertEqual(len(_drive(cache, 2)), 2)
        self.assertEqual(_backed(cache.tree_core, nodes), [False] * 2)

    def test_reclaim_digest_changes_so_ranks_can_cross_check(self):
        cache = _cache(is_write_back=False)
        _chain(cache, 2)
        before = cache.tree_core.write_back_duplicate_reclaim_digest
        _drive(cache, 1)
        self.assertNotEqual(before, cache.tree_core.write_back_duplicate_reclaim_digest)
