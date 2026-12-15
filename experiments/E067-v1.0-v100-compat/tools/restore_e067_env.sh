#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
TOOLS="$ROOT/experiments/M01-v100-v100-compat/tools"
ENV_DIR="${E067_ENV_DIR:-/data/t011/venv/e067-py312}"
BASE=/data/t011/venv/sglang/lib/python3.12/site-packages
FLASHINFER_WHEEL=/data/t011/wheels/flashinfer_python-0.6.12-py3-none-any.whl

test -d "$BASE/torch" || { echo "Missing shared Torch base: $BASE" >&2; exit 2; }
test -f "$FLASHINFER_WHEEL" || { echo "Missing retained FlashInfer wheel: $FLASHINFER_WHEEL" >&2; exit 2; }
if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  mkdir -p "$(dirname "$ENV_DIR")"
  python3 -m venv --system-site-packages "$ENV_DIR"
fi

"$ENV_DIR/bin/python" -m pip install --no-cache-dir --no-deps \
  'transformers==5.19.0' \
  'tokenizers==0.23.2' \
  'xgrammar==0.2.7' \
  'huggingface-hub==1.33.0' \
  "$FLASHINFER_WHEEL" \
  'flashinfer-cubin==0.6.12' \
  'cuda-python==12.8.0' \
  'cuda-bindings==12.8.0' \
  'cuda-tile==1.8.1'

E067_PYTHON="$ENV_DIR/bin/python" "$TOOLS/run_isolated.sh" - <<'PY'
import importlib
import importlib.metadata as metadata
from pathlib import Path

import sglang
import sgl_kernel
import torch
import triton

expected = {
    "transformers": "5.19.0",
    "tokenizers": "0.23.2",
    "xgrammar": "0.2.7",
    "huggingface-hub": "1.33.0",
    "flashinfer-python": "0.6.12",
    "flashinfer-cubin": "0.6.12",
    "cuda-python": "12.8.0",
    "cuda-bindings": "12.8.0",
    "cuda-tile": "1.8.1",
}
for name, version in expected.items():
    actual = metadata.version(name)
    if actual != version:
        raise SystemExit(f"{name}: expected {version}, got {actual}")
for module in ("transformers", "tokenizers", "xgrammar", "flashinfer", "cuda.bindings", "cuda.tile", "flashinfer.comm"):
    importlib.import_module(module)
if torch.__version__ != "2.9.1+cu128" or torch.version.cuda != "12.8":
    raise SystemExit(f"unexpected Torch build: {torch.__version__}, CUDA {torch.version.cuda}")
if triton.__version__ != "3.5.1" or metadata.version("sglang-kernel") != "0.4.3":
    raise SystemExit("shared Triton/SM70 sglang-kernel versions do not match the E067 stack")
if not str(Path(sglang.__file__).resolve()).startswith(str(Path.cwd() / "python")):
    raise SystemExit(f"SGLang did not import from the current worktree: {sglang.__file__}")
if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
    raise SystemExit("the selected V100 CUDA device is not available as SM70")
print("E067 isolated environment import and V100 identity: PASS")
PY
