#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
ENV=/var/tmp/e067-venv/py312 # Existing validated environment; retained by identity
BASE=/data/t011/venv/sglang/lib/python3.12/site-packages
POC_ENV="$ENV/lib/python3.12/site-packages"
OVERLAY=/var/tmp/e067-v29-overlay # Existing validated overlay; retained by identity
CUDA="$BASE/nvidia"
export CUDA_HOME=/data/t011/toolkit/cuda-12.8.1
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA/cuda_runtime/lib:$CUDA/cublas/lib:$CUDA/cuda_nvrtc/lib:$CUDA/cufft/lib:$CUDA/cusolver/lib:$CUDA/cusparse/lib:$CUDA/cuda_cupti/lib:$CUDA/curand/lib:$CUDA/nvtx/lib:$CUDA/nvjitlink/lib:$POC_ENV/nvidia/nccl/lib:$POC_ENV/nvidia/cudnn/lib:$POC_ENV/nvidia/cusparselt/lib:$POC_ENV/nvidia/nvshmem/lib"
# Prefer the already-validated V100 Torch 2.9.1+cu128 stack and its matching
# SM70 sgl_kernel 0.4.3 artifact. Keep this repository's Python tree first so
# imports never fall back to the installed SGLang package; use site-packages only
# for dependencies absent from the established runtime.
export PYTHONPATH="$ROOT/python:$OVERLAY:$BASE:$POC_ENV"
if [[ -n "${M01_SESSION_BOUNDARY_PROBE_DIR:-}" ]]; then
  export PYTHONPATH="$M01_SESSION_BOUNDARY_PROBE_DIR:$PYTHONPATH"
fi
exec "$ENV/bin/python" "$@"
