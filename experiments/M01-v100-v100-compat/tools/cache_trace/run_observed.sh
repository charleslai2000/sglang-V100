#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ENV=/var/tmp/e067-venv/py312
BASE=/data/t011/venv/sglang/lib/python3.12/site-packages
POC_ENV="$ENV/lib/python3.12/site-packages"
OVERLAY=/var/tmp/e067-v29-overlay
CUDA="$BASE/nvidia"
export CUDA_HOME=/data/t011/toolkit/cuda-12.8.1
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA/cuda_runtime/lib:$CUDA/cublas/lib:$CUDA/cuda_nvrtc/lib:$CUDA/cufft/lib:$CUDA/cusolver/lib:$CUDA/cusparse/lib:$CUDA/cuda_cupti/lib:$CUDA/curand/lib:$CUDA/nvtx/lib:$CUDA/nvjitlink/lib:$POC_ENV/nvidia/nccl/lib:$POC_ENV/nvidia/cudnn/lib:$POC_ENV/nvidia/cusparselt/lib:$POC_ENV/nvidia/nvshmem/lib"
export PYTHONPATH="$ROOT/tools/cache_trace:$ROOT/source/python:$OVERLAY:$BASE:$POC_ENV"
export M01_CACHE_TRACE=1
export M01_CACHE_TRACE_FILE="${M01_CACHE_TRACE_FILE:-$ROOT/evidence/m01-cache-tree-trace.jsonl}"
exec "$ENV/bin/python" "$@"
