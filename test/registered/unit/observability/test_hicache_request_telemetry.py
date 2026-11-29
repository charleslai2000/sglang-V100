"""``hicache_request.v1`` derivation: conservation, attribution and honesty.

The telemetry may only report what the serving path actually proved. These
cases pin the three ways it could lie: an unproven durability grant, an L3
attribution lost when the pages were staged through host memory, and a
contradictory or mismatched fact set being published as a value.

Run with:
    python3 -m pytest test/registered/unit/observability/test_hicache_request_telemetry.py -v
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from sglang.srt.mem_cache.hicache_request_trace import (
    HiCacheRequestTrace,
    HiCacheTraceRegistry,
)
from sglang.srt.observability.hicache_request_telemetry import (
    HICACHE_TELEMETRY_SCHEMA,
    build_request_telemetry,
    classify_match_source,
    derive_accounting,
)
from sglang.test.test_utils import CustomTestCase


class TestAccounting(CustomTestCase):
    def test_conservation_splits_prompt_into_cached_and_newly_prefilled(self):
        out = derive_accounting(
            prompt_tokens=4096, l1_tokens=1024, l2_tokens=1024, l3_tokens=1024
        )
        self.assertTrue(out["tier_conservation_valid"])
        self.assertEqual(out["newly_prefilled_tokens"], 1024)

    def test_over_large_cached_count_invalidates_conservation(self):
        out = derive_accounting(
            prompt_tokens=100, l1_tokens=60, l2_tokens=60, l3_tokens=0
        )
        self.assertFalse(out["tier_conservation_valid"])
        self.assertIsNone(out["newly_prefilled_tokens"])
        self.assertIsNone(out["avoidable_recompute_tokens"])

    def test_avoidable_recompute_needs_a_proven_durable_prefix(self):
        unproven = derive_accounting(
            prompt_tokens=4096,
            l1_tokens=0,
            l2_tokens=0,
            l3_tokens=1024,
            durable_reusable_prefix_tokens=None,
        )
        self.assertIsNone(unproven["avoidable_recompute_tokens"])

        proven = derive_accounting(
            prompt_tokens=4096,
            l1_tokens=0,
            l2_tokens=0,
            l3_tokens=1024,
            durable_reusable_prefix_tokens=3072,
        )
        self.assertEqual(proven["avoidable_recompute_tokens"], 2048)

    def test_missing_counters_stay_unknown(self):
        out = derive_accounting(
            prompt_tokens=None, l1_tokens=0, l2_tokens=0, l3_tokens=0
        )
        self.assertFalse(out["tier_conservation_valid"])
        self.assertIsNone(out["cached_tokens"])


class TestAttribution(CustomTestCase):
    def test_l3_attribution_survives_host_staging(self):
        """Pages read from L3 into host memory are still an L3 restore."""
        source = classify_match_source(
            l1_tokens=0,
            l2_tokens=0,
            l3_tokens=2048,
            matched_tokens=2048,
            restore_source="l3_via_host_staging",
        )
        self.assertEqual(source, "l3_via_host")

    def test_l3_attribution_without_staging(self):
        self.assertEqual(
            classify_match_source(
                l1_tokens=0,
                l2_tokens=0,
                l3_tokens=1024,
                matched_tokens=1024,
                restore_source="l3",
            ),
            "l3",
        )

    def test_multi_tier_match_is_mixed_not_rounded(self):
        self.assertEqual(
            classify_match_source(
                l1_tokens=512,
                l2_tokens=512,
                l3_tokens=1024,
                matched_tokens=2048,
                restore_source="l3",
            ),
            "mixed",
        )

    def test_device_only_match(self):
        self.assertEqual(
            classify_match_source(
                l1_tokens=1024,
                l2_tokens=0,
                l3_tokens=0,
                matched_tokens=1024,
                restore_source=None,
            ),
            "device",
        )

    def test_nothing_matched_is_newly_prefilled(self):
        self.assertEqual(
            classify_match_source(
                l1_tokens=0,
                l2_tokens=0,
                l3_tokens=0,
                matched_tokens=0,
                restore_source=None,
            ),
            "newly_prefilled",
        )


class TestBuild(CustomTestCase):
    def _facts(self, **overrides):
        trace = HiCacheRequestTrace("rid-1", attempt_id=3)
        trace.mark_enqueue()
        trace.mark_query_start()
        trace.mark_query_end()
        trace.mark_ready()
        trace.note_restore(
            source="l3_via_host_staging",
            tokens=2048,
            completed_pools={"swa": 8, "mamba": 1},
        )
        facts = trace.facts()
        facts.update(
            {
                "prompt_tokens": 4096,
                "l1_tokens": 0,
                "l2_tokens": 0,
                "l3_tokens": 2048,
                "matched_tokens": 2048,
                "required_pools": ["swa", "mamba"],
                "request_created_s": 100.0,
                "request_first_token_s": 100.5,
                "request_finished_s": 101.0,
            }
        )
        facts.update(overrides)
        return facts

    def test_schema_and_conservation(self):
        out = build_request_telemetry(self._facts())
        self.assertEqual(out["schema"], HICACHE_TELEMETRY_SCHEMA)
        self.assertEqual(out["newly_prefilled_tokens"], 2048)
        self.assertTrue(out["tier_conservation_valid"])

    def test_durable_credit_is_unknown_without_proof(self):
        out = build_request_telemetry(self._facts())
        self.assertIsNone(out["durable_reusable_prefix_tokens"])
        self.assertIsNone(out["avoidable_recompute_tokens"])
        self.assertEqual(out["outcome"], "partial")
        self.assertEqual(out["partial_reason"], "durable_unknown")

    def test_durable_credit_requires_the_proof_flag(self):
        out = build_request_telemetry(self._facts(durable_proven=True))
        self.assertEqual(out["durable_reusable_prefix_tokens"], 2048)
        self.assertEqual(out["avoidable_recompute_tokens"], 0)
        self.assertEqual(out["outcome"], "complete")

    def test_per_pool_completion_is_reported(self):
        out = build_request_telemetry(self._facts())
        self.assertEqual(out["completed_pools"], {"swa": 8, "mamba": 1})
        self.assertTrue(out["hybrid_restore_complete"])

    def test_incomplete_pool_makes_the_restore_partial(self):
        facts = self._facts(durable_proven=True)
        facts["completed_pools"] = {"swa": 8}
        out = build_request_telemetry(facts)
        self.assertFalse(out["hybrid_restore_complete"])
        self.assertEqual(out["outcome"], "partial")
        self.assertEqual(out["partial_reason"], "pools_incomplete")

    def test_attempt_mismatch_invalidates_and_drops_dependent_fields(self):
        out = build_request_telemetry(
            self._facts(observed_attempt_id=4, prefetch_attempt_id=3)
        )
        self.assertEqual(out["outcome"], "invalid")
        self.assertEqual(out["invalid_reason"], "attempt_mismatch")
        self.assertEqual(out["stage_latency_seconds"], {})

    def test_clock_order_violation_is_flagged(self):
        facts = self._facts()
        facts["request_first_token_s"] = 99.0
        out = build_request_telemetry(facts)
        self.assertEqual(out["invalid_reason"], "clock_order")
        self.assertEqual(out["request_stage_seconds"], {})

    def test_reclaim_facts_are_carried_through(self):
        trace = HiCacheRequestTrace("rid-2")
        trace.note_staging(
            need_tokens=4096,
            capacity_tokens=512,
            reclaim_want=4096,
            reclaim_released=4096,
            reclaim_passes=3,
        )
        facts = trace.facts()
        out = build_request_telemetry(facts)
        self.assertEqual(out["host_need_tokens"], 4096)
        self.assertEqual(out["host_capacity_tokens"], 512)
        self.assertEqual(out["reclaim_released_tokens"], 4096)
        self.assertEqual(out["reclaim_passes"], 3)


class TestTraceRegistry(CustomTestCase):
    def test_one_trace_per_rid_and_bounded(self):
        registry = HiCacheTraceRegistry(max_entries=2)
        first = registry.get_or_create("a")
        self.assertIs(first, registry.get_or_create("a"))
        registry.get_or_create("b")
        registry.get_or_create("c")
        self.assertIsNone(registry.peek("a"))
        self.assertEqual(len(registry), 2)

    def test_attempt_id_refreshes_on_reuse(self):
        registry = HiCacheTraceRegistry()
        registry.get_or_create("a", 1)
        self.assertEqual(registry.get_or_create("a", 2).attempt_id, 2)

    def test_pop_consumes_once(self):
        registry = HiCacheTraceRegistry()
        registry.get_or_create("a")
        self.assertIsNotNone(registry.pop("a"))
        self.assertIsNone(registry.pop("a"))

class TestSerializationCarriesTelemetry(CustomTestCase):
    """The scheduler time stats must carry the object across the IPC hop."""

    def test_scheduler_state_includes_hicache_telemetry(self):
        from sglang.srt.observability.req_time_stats import SchedulerReqTimeStats

        stats = SchedulerReqTimeStats()
        stats.enable_metrics = True
        stats.has_timing_data = True
        stats.hicache_telemetry = {"schema": "hicache_request.v1"}
        state = stats.__getstate__()
        self.assertEqual(state["hicache_telemetry"], {"schema": "hicache_request.v1"})

    def test_state_omits_telemetry_when_unset(self):
        from sglang.srt.observability.req_time_stats import SchedulerReqTimeStats

        stats = SchedulerReqTimeStats()
        stats.enable_metrics = True
        stats.has_timing_data = True
        self.assertIsNone(stats.__getstate__().get("hicache_telemetry"))


class TestQueryMarks(CustomTestCase):
    """Cache-mode prefetch marks: query span, match authority, ready."""

    def _trace(self):
        from sglang.srt.mem_cache.hicache_request_trace import HiCacheRequestTrace

        return HiCacheRequestTrace("rid")

    def test_query_span_and_match_are_recorded(self):
        trace = self._trace()
        trace.mark_query_start()
        trace.mark_query_end()
        trace.note_match(matched_tokens=4096, authority="storage")
        trace.mark_ready()
        facts = trace.facts()
        self.assertEqual(facts["matched_tokens"], 4096)
        self.assertEqual(facts["matched_authority"], "storage")
        telemetry = build_request_telemetry(
            dict(facts, rid="rid", prompt_tokens=4101, l1_tokens=0, l2_tokens=0,
                 l3_tokens=4096)
        )
        stages = telemetry["stage_latency_seconds"]
        self.assertIn("storage_query", stages)
        self.assertIn("prefetch_to_ready", stages)

    def test_unmarked_span_stays_absent(self):
        trace = self._trace()
        trace.mark_query_start()
        telemetry = build_request_telemetry(
            dict(trace.facts(), rid="rid", prompt_tokens=8, l1_tokens=0,
                 l2_tokens=0, l3_tokens=0)
        )
        self.assertEqual(telemetry["stage_latency_seconds"], {})
