"""CPU contracts for the opt-in E067 Breakable Prefill Graph route."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.model_executor.model_runner import (
    ModelRunner,
    _e067_p06_transaction_graph_allowed,
    _e067_transient_probe_prefill_graph_eligible,
)
from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
    has_hybrid_graph_handlers,
    index_attention_layers_by_global_id,
)
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    compute_attention_and_moe_layers,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _probe_batch(**overrides):
    values = {
        "_e067_micro_extend_transaction": True,
        "_e067_micro_extend_modes": ("transient_probe",) * 8,
        "_e067_micro_extend_span_lengths": (2,) * 8,
        "batch_size": 8,
        "input_ids": list(range(16)),
        "forward_mode": SimpleNamespace(is_extend=lambda: True),
        "extend_seq_lens_cpu": [2] * 8,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class TestE067TransientProbePrefillGraphEligibility(unittest.TestCase):
    def test_only_full_b8_q_len_two_probe_transactions_qualify(self):
        self.assertTrue(_e067_transient_probe_prefill_graph_eligible(_probe_batch()))
        self.assertTrue(
            _e067_transient_probe_prefill_graph_eligible(
                _probe_batch(extend_seq_lens_cpu=torch.tensor([2] * 8))
            )
        )
        cases = (
            {"_e067_micro_extend_transaction": False},
            {"_e067_micro_extend_modes": ("append",) * 8},
            {"_e067_micro_extend_modes": ("transient_probe",) * 7 + ("append",)},
            {"_e067_micro_extend_span_lengths": (2,) * 7 + (1,)},
            {"batch_size": 7},
            {"input_ids": list(range(15))},
            {"extend_seq_lens_cpu": [2] * 7 + [1]},
            {"forward_mode": SimpleNamespace(is_extend=lambda: False)},
        )
        for overrides in cases:
            with self.subTest(overrides=overrides):
                self.assertFalse(
                    _e067_transient_probe_prefill_graph_eligible(
                        _probe_batch(**overrides)
                    )
                )

    def test_p06_control_and_replay_dispatch_are_separate(self):
        self.assertFalse(
            _e067_p06_transaction_graph_allowed(
                experiment_support=True,
                is_transaction=True,
                replay_enabled=False,
                eligible_probe=True,
                breakable_backend=True,
                native_token_pool_eligible=True,
            )
        )
        self.assertTrue(
            _e067_p06_transaction_graph_allowed(
                experiment_support=True,
                is_transaction=True,
                replay_enabled=True,
                eligible_probe=True,
                breakable_backend=True,
                native_token_pool_eligible=True,
            )
        )
        for overrides in (
            {"eligible_probe": False},
            {"breakable_backend": False},
        ):
            options = {
                "experiment_support": True,
                "is_transaction": True,
                "replay_enabled": True,
                "eligible_probe": True,
                "breakable_backend": True,
                "native_token_pool_eligible": True,
            }
            options.update(overrides)
            with self.subTest(options=options):
                self.assertFalse(_e067_p06_transaction_graph_allowed(**options))

    def test_closed_experiment_and_p06_ordinary_prefill_routing(self):
        self.assertTrue(
            _e067_p06_transaction_graph_allowed(
                experiment_support=False,
                is_transaction=True,
                replay_enabled=False,
                eligible_probe=False,
                breakable_backend=False,
                native_token_pool_eligible=True,
            )
        )
        self.assertFalse(
            _e067_p06_transaction_graph_allowed(
                experiment_support=True,
                is_transaction=False,
                replay_enabled=False,
                eligible_probe=False,
                breakable_backend=True,
                native_token_pool_eligible=True,
            )
        )
        self.assertFalse(
            _e067_p06_transaction_graph_allowed(
                experiment_support=False,
                is_transaction=True,
                replay_enabled=True,
                eligible_probe=False,
                breakable_backend=True,
                native_token_pool_eligible=True,
            )
        )
        self.assertTrue(
            _e067_p06_transaction_graph_allowed(
                experiment_support=False,
                is_transaction=False,
                replay_enabled=True,
                eligible_probe=False,
                breakable_backend=False,
                native_token_pool_eligible=True,
            )
        )

    def test_ordinary_prefill_without_transaction_marker_does_not_qualify(self):
        batch = _probe_batch()
        del batch._e067_micro_extend_transaction
        self.assertFalse(_e067_transient_probe_prefill_graph_eligible(batch))

    def test_token_pool_readout_never_enters_prefill_graph(self):
        common = {
            "eligible_probe": True,
            "breakable_backend": True,
        }
        pooled_probe = _probe_batch(token_indices_to_pool=[0] * 8)
        for experiment_support in (False, True):
            for replay_enabled in (False, True):
                for is_transaction in (False, True):
                    with self.subTest(
                        experiment_support=experiment_support,
                        replay_enabled=replay_enabled,
                        is_transaction=is_transaction,
                    ):
                        self.assertFalse(
                            _e067_p06_transaction_graph_allowed(
                                **common,
                                experiment_support=experiment_support,
                                replay_enabled=replay_enabled,
                                is_transaction=is_transaction,
                                native_token_pool_eligible=(
                                    pooled_probe.token_indices_to_pool is None
                                ),
                            )
                        )
        unpooled_probe = _probe_batch(token_indices_to_pool=None)
        self.assertTrue(
            _e067_p06_transaction_graph_allowed(
                **common,
                experiment_support=True,
                is_transaction=True,
                replay_enabled=True,
                native_token_pool_eligible=(
                    unpooled_probe.token_indices_to_pool is None
                ),
            )
        )


class TestLfm3ShortConvHybridGraphHandler(unittest.TestCase):
    def test_conv_and_attention_handlers_keep_global_layer_slots(self):
        conv = SimpleNamespace(
            layer_idx=0, layer_id=0, e067_p06_graph_handler=True
        )
        attention = SimpleNamespace(layer_id=1)
        layer_model = SimpleNamespace(
            supports_hybrid_prefill_graph=True,
            layers=[
                SimpleNamespace(conv=conv),
                SimpleNamespace(self_attn=SimpleNamespace(attn=attention)),
            ],
        )
        layers = compute_attention_and_moe_layers(layer_model)
        indexed_attention, indexed_mha = index_attention_layers_by_global_id(
            layers.attention_layers,
            layers.mha_companion_layers,
            layer_model,
        )

        self.assertIs(indexed_attention[0], conv)
        self.assertIs(indexed_attention[1], attention)
        self.assertTrue(
            has_hybrid_graph_handlers(
                attention_layers=indexed_attention,
                moe_layers=layers.moe_layers,
                start_layer=0,
                end_layer=2,
            )
        )
        self.assertEqual(indexed_mha, [None, None])

    def test_conv_handler_is_absent_when_hybrid_support_is_closed(self):
        conv = SimpleNamespace(layer_idx=0, e067_p06_graph_handler=True)
        layer_model = SimpleNamespace(
            supports_hybrid_prefill_graph=False,
            layers=[SimpleNamespace(conv=conv)],
        )
        layers = compute_attention_and_moe_layers(layer_model)
        self.assertEqual(layers.attention_layers, [None])


class TestE067PrefillDispatchStats(unittest.TestCase):
    def test_control_eager_and_selected_replay_both_count_final_dispatch(self):
        runner = ModelRunner.__new__(ModelRunner)
        runner._e067_prefill_bcg_stats = ModelRunner._new_e067_prefill_bcg_stats()
        runner.prefill_cuda_graph_runner = SimpleNamespace(backend=None)
        runner.graph_time_usage = {}
        runner.graph_memory_usage = {}
        batch = _probe_batch()
        runner._record_e067_prefill_bcg_forward(
            batch, replay=False, fallback_reason="p0_control_eager"
        )
        runner._record_e067_prefill_bcg_forward(
            batch, replay=True, fallback_reason=None
        )
        stats = runner.get_e067_prefill_bcg_stats()
        self.assertEqual(stats["transaction_forwards"], 2)
        self.assertEqual(stats["qualified_probe_forwards"], 2)
        self.assertEqual(stats["eager_forwards"], 1)
        self.assertEqual(stats["replays"], 1)
        self.assertEqual(stats["fallbacks"], {})
        self.assertEqual(stats["eager_reasons"], {"p0_control_eager": 1})


class TestE067DecodeGraphStats(unittest.TestCase):
    def test_periodic_flush_keeps_cumulative_tail_for_readback(self):
        runner = ModelRunner.__new__(ModelRunner)
        runner._e067_decode_graph_stats = ModelRunner._new_e067_decode_graph_stats()
        runner._e067_decode_graph_stats.update(
            forwards=3,
            replays=3,
            rows=89,
            replay_rows=89,
            padded_rows=96,
            batch_sizes={"29": 2, "31": 1},
            replay_buckets={"29->32": 2, "31->32": 1},
        )

        runner._flush_e067_decode_graph_stats()

        snapshot = runner.get_e067_decode_graph_stats()
        self.assertEqual(snapshot["forwards"], 3)
        self.assertEqual(snapshot["replays"], 3)
        self.assertEqual(snapshot["rows"], 89)
        self.assertEqual(snapshot["row_coverage"], 1.0)
        snapshot["batch_sizes"].clear()
        self.assertEqual(
            runner.get_e067_decode_graph_stats()["batch_sizes"],
            {"29": 2, "31": 1},
        )


if __name__ == "__main__":
    unittest.main()
