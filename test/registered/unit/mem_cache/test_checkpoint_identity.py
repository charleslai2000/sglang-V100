"""Checkpoint identity must follow content, not file names or sizes."""

import os
import tempfile

from sglang.srt.mem_cache.hicache_storage import checkpoint_identity
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestCheckpointIdentity(CustomTestCase):
    def _make(self, root, payload: bytes, name="model.safetensors"):
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, name), "wb") as handle:
            handle.write(payload)
        with open(os.path.join(root, "config.json"), "wb") as handle:
            handle.write(b'{"hidden_size": 8}')
        return root

    def test_same_name_and_size_different_content_differs(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self._make(os.path.join(tmp, "a"), b"A" * 4096)
            b = self._make(os.path.join(tmp, "b"), b"B" * 4096)
            self.assertEqual(os.path.getsize(os.path.join(a, "model.safetensors")),
                             os.path.getsize(os.path.join(b, "model.safetensors")))
            self.assertNotEqual(checkpoint_identity(a), checkpoint_identity(b))

    def test_stable_for_unchanged_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self._make(os.path.join(tmp, "a"), b"weights" * 100)
            self.assertEqual(checkpoint_identity(a), checkpoint_identity(a))
            self.assertTrue(checkpoint_identity(a).startswith("sha"))

    def test_revision_wins_over_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self._make(os.path.join(tmp, "a"), b"x")
            self.assertEqual(checkpoint_identity(a, "main-2026-01-01"), "main-2026-01")

    def test_missing_path_is_identity_unknown(self):
        self.assertIsNone(checkpoint_identity("/nonexistent-model-path"))
        self.assertIsNone(checkpoint_identity(None))


if __name__ == "__main__":
    import pytest

    pytest.main([__file__])
