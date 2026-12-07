import importlib.util
import sys

# These pre-existing wheels in the comparison environment were built against cu128.
# Prevent their unrelated C++ ABI registration from masking Python fallback imports.
sys.modules["torchvision"] = None
sys.modules["sgl_kernel"] = None

try:
    from sglang.srt.models import lfm3
except Exception as exc:
    print("lfm3_import=FAIL", type(exc).__name__, str(exc))
    raise

print("lfm3_import=PASS", lfm3.__file__)
print("v100_uses_cute_conv=", lfm3._use_cute_conv)
print("torch=", lfm3.torch.__version__)
PY