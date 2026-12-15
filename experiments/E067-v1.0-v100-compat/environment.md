# E067 V100 runtime restoration

## Identity and retained assets

- Host/GPU: `v100-svr1`, Tesla V100-SXM2-16GB, UUID `GPU-eaeb0cc6-58aa-8413-bef3-7fb075992189`, driver `580.196.07`.
- CUDA toolkit: `/data/t011/toolkit/cuda-12.8.1`, `nvcc 12.8.93`.
- Model: `/var/tmp/lfm3` is a symlink to `/data/t011/models_lfm3/lfm3`; the model is unchanged and was reused read-only.
- Shared base runtime: `/data/t011/venv/sglang/lib/python3.12/site-packages` retains Python 3.12 packages including Torch `2.9.1+cu128`, Triton `3.5.1`, SM70 `sgl_kernel 0.4.3`, FlashInfer cubin `0.6.11.post1`, and FlashInfer Python `0.6.12` wheel source.
- Missing paths at takeover: `/var/tmp/e067-venv/py312` and `/var/tmp/e067-v29-overlay`. Their contents were not found in Git, local artifact directories, or the examined `/var/tmp` and `/data/tmp` manifest/install-record search. Historical service logs and checked-in E067/E068 evidence remain present. No disk recovery or rollback was attempted.

The previous overlay's exact file inventory and build/install recipe were not recoverable. Logs show it shadowed Python modules under `torch`, `triton`, `sgl_kernel`, and dependency packages, so it is not represented as byte-identical. The replacement below reconstructs the recorded package versions and validates the selected imports and real V100 paths. This difference is recorded as a restoration limitation.

## Reconstructed persistent environment

- Venv: `/data/t011/venv/e067-py312`, Python `3.12.3`, created with `--system-site-packages`. It is outside the repository and must be retained for subsequent E067 runs.
- Isolated packages installed into this venv: `transformers 5.19.0`, `tokenizers 0.23.2`, `xgrammar 0.2.7`, `huggingface-hub 1.33.0`, `flashinfer-python 0.6.12`, matching `flashinfer-cubin 0.6.12`, `cuda-python 12.8.0`, `cuda-bindings 12.8.0`, and `cuda-tile 1.8.1`.
- FlashInfer Python wheel: `/data/t011/wheels/flashinfer_python-0.6.12-py3-none-any.whl`, SHA-256 `0c7a01e586b4796810d974cbf13a9c0eb2ade6a94d12e3220cf7782a1c09b8d3`.
- Retained base wheels: Torch `2.9.1+cu128`, SHA-256 `7cb4018f4ce68b61fd3ef87dc1c4ca520731c7b5b200e360ad47b612d7844063`; Triton `3.5.1`, SHA-256 `d2c6b915a03888ab931a9fd3e55ba36785e1fe70cbea0b40c6ef93b20fc85232`; SM70 kernel wheel `sglang_kernel 0.4.3`, SHA-256 `8e416837545bf58f4d451389e20da3d83cfecdc2a06594f9f762b4887955e950`.
- `flashinfer-cubin 0.6.12` was installed from the pinned PyPI version because the shared base's `0.6.11.post1` did not match `flashinfer-python 0.6.12`; the base installation was not modified.
- `cuda-python`/`cuda-bindings 12.8.0` match the installed CUDA 12.8 toolkit. FlashInfer 0.6.12 imports `cuda.tile` through its `comm` package, so its declared `cuda-tile` Python module (`1.8.1`) is also present. No CUDA 13 Python/toolkit package was installed.
- Launcher: `experiments/M01-v100-v100-compat/tools/run_isolated.sh`. It places the current repository `python/` first, then the E067 venv packages, then the shared base packages, and sets CUDA 12.8.1 runtime library paths. Confirm with `experiments/M01-v100-v100-compat/tools/run_isolated.sh -c 'import sglang, torch, triton, sgl_kernel, transformers, tokenizers, xgrammar, flashinfer; print(sglang.__file__)'`.

Observed imports: SGLang from the current worktree; Torch `2.9.1+cu128`, Triton `3.5.1`, `sgl_kernel 0.4.3`, Transformers `5.19.0`, Tokenizers `0.23.2`, XGrammar `0.2.7`, FlashInfer `0.6.12`, `cuda.bindings`, and `cuda.tile`. CUDA reports V100 compute capability `(7, 0)` and includes `sm_70` in the compiled architecture list. The standalone Triton add kernel and CUDA Graph replay both passed on this V100.

The original environment could not be restored byte-for-byte because its overlay was deleted. Final environment acceptance therefore depends on the recorded LFM3 server, Micro-Extend, and Oracle runs on this reconstructed stack, not on the import smoke alone.
