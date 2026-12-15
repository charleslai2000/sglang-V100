#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
ENV="${E067_PYTHON:-/data/t011/venv/e067-py312/bin/python}"
POC_ENV="$(cd "$(dirname "$ENV")/../lib/python3.12/site-packages" && pwd)"
BASE=/data/t011/venv/sglang/lib/python3.12/site-packages
CUDA="$BASE/nvidia"
export CUDA_HOME=/data/t011/toolkit/cuda-12.8.1
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA/cuda_runtime/lib:$CUDA/cublas/lib:$CUDA/cuda_nvrtc/lib:$CUDA/cufft/lib:$CUDA/cusolver/lib:$CUDA/cusparse/lib:$CUDA/cuda_cupti/lib:$CUDA/curand/lib:$CUDA/nvtx/lib:$CUDA/nvjitlink/lib:$CUDA/nccl/lib:$CUDA/cudnn/lib:$CUDA/cusparselt/lib:$CUDA/nvshmem/lib"
# Prefer the already-validated V100 Torch 2.9.1+cu128 stack and its matching
# SM70 sgl_kernel 0.4.3 artifact. Keep this repository's Python tree first so
# imports never fall back to the installed SGLang package; use site-packages only
# for dependencies absent from the established runtime.
export PYTHONPATH="$ROOT/python:$POC_ENV:$BASE"
if [[ -n "${M01_SESSION_BOUNDARY_PROBE_DIR:-}" ]]; then
  export PYTHONPATH="$M01_SESSION_BOUNDARY_PROBE_DIR:$PYTHONPATH"
fi
if [[ ! -x "$ENV" ]]; then
  echo "E067 Python environment not found: $ENV" >&2
  exit 2
fi
exec "$ENV" "$@"
