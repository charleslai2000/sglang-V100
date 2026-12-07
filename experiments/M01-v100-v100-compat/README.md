# M01 — official v1.0.0 V100 compatibility PoC

This directory evaluates and ports the official SGLang `v1.0.0` source for a bounded Tesla V100/SM70, LFM3 FP16 PoC under no-driver-change/no-CUDA-13 constraints. `source/` is a separate worktree rooted at official SHA `168f85b3a1d85935da845cef2dd7fdd777329db1`; compatibility commits live only on `e067-v1.0-v100-compat`, separate from the parent repository and E066 fallback baseline.

## Current result

**Functional PoC demonstrated; not accepted as complete serving/performance delivery.** On the actual V100, the isolated source runs LFM3 FP16 requests through HTTP and the OpenAI Python SDK, passes the standalone width-7 Conv output/state oracle exactly, and captures/replays the bs=1 decode CUDA Graph. Radix cache hit behavior, explicit Abort cleanup, end-to-end model numerical parity, capacity/lifecycle stress and E064 performance parity remain unverified. See `results.md` for bounded OBSERVED / INFERRED / UNRESOLVED claims.

The successful service stack used PyTorch 2.9.1+cu128, Triton 3.5.1, CUDA toolkit 12.8.1, and a prebuilt SM70 `sglang-kernel` 0.4.3 artifact via an isolated Python overlay. The published official 0.4.11 wheel lacks SM70 `common_ops` and expects CUDA 13 libraries; version-check bypass is PoC-only. No system CUDA, driver, production environment, or model weights were changed.

## Reproduction

The isolated Python environment resides outside the repository at `/var/tmp/m01-venv/py312`; the existing model is read-only reused through `/var/tmp/lfm3`. `tools/run_isolated.sh` prioritizes the PoC source and isolated environment.

```bash
experiments/M01-v1.0-v100-compat/tools/run_isolated.sh \
  experiments/M01-v1.0-v100-compat/tools/conv_kernel_oracle.py
experiments/M01-v1.0-v100-compat/tools/run_isolated.sh \
  experiments/M01-v1.0-v100-compat/tools/quick_service_check.py
```

The compatibility branch is pushed as `origin/e067-v1.0-v100-compat`; its current commits and commit IDs are listed in `results.md`. Original official-source failure probes and logs are preserved under `evidence/`.
