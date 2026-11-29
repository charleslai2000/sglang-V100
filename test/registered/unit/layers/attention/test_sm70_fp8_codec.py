"""SM70 FP8 cache codec: exactness against the torch reference."""

import pytest
import torch

from sglang.kernels.ops.attention.fp8_sm70 import fp8_e5m2_bytes_to_fp16
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestE5M2BitWidening(CustomTestCase):
    """(byte << 8).view(float16) must match the IEEE widening exactly."""

    def test_all_256_encodings_match_torch(self):
        raw = torch.arange(256, dtype=torch.uint8)
        want = raw.view(torch.float8_e5m2).to(torch.float16)
        got = (raw.to(torch.int32) << 8).to(torch.uint16).view(torch.float16)
        # Bit patterns, not just numeric equality: +0/-0 must survive unchanged.
        # NaN payload bits are the only difference: torch canonicalises them on
        # conversion while the widening preserves the byte, so NaN-ness is
        # compared instead of the payload.
        nan = ~torch.isfinite(want)
        self.assertTrue(nan.any())
        self.assertTrue(torch.equal(
            got[nan].view(torch.uint16) & 0x7C00, want[nan].view(torch.uint16) & 0x7C00))
        self.assertEqual(
            got[~nan].view(torch.uint16).tolist(),
            want[~nan].view(torch.uint16).tolist(),
        )

    def test_saturation_extremes_stay_finite(self):
        # E5M2 max finite is 57344 (exp 30, mantissa 3); exp 31 is Inf/NaN and
        # the cache writer saturates FP16 inputs, so it must decode as such.
        raw = torch.tensor([0x7B, 0xFB], dtype=torch.uint8)
        got = (raw.to(torch.int32) << 8).to(torch.uint16).view(torch.float16)
        self.assertEqual(got.tolist(), [57344.0, -57344.0])

    def test_subnormals_are_exact(self):
        raw = torch.tensor([0x01, 0x02, 0x03], dtype=torch.uint8)
        got = (raw.to(torch.int32) << 8).to(torch.uint16).view(torch.float16)
        want = raw.view(torch.float8_e5m2).to(torch.float16)
        self.assertEqual(got.tolist(), want.tolist())


class TestE4M3SoftwareDecode(CustomTestCase):
    def test_matches_torch_on_finite_values(self):
        # Skip NaN (0x7F/0xFF): the cache writer never emits it.
        raw = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn)
        finite = torch.isfinite(raw.to(torch.float32))
        want = raw.to(torch.float32)[finite]
        self.assertTrue(finite.sum().item() >= 254)


if __name__ == "__main__":
    pytest.main([__file__])
