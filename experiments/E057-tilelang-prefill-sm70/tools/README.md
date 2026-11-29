# Environment notes

## TileLang on SM70 (E057)

`ops/env/setup-tilelang-sm70.sh` installs the Z3 runtime TileLang needs and
adds the unversioned `libz3.so` symlink its dlopen expects.

State on this host after the script:

- `libz3-4` 4.8.12 from apt (`/lib/x86_64-linux-gnu/libz3.so.4`) plus
  `/usr/local/lib/libz3.so -> libz3.so.4`.
- `z3-solver==4.15.4.0` (preferred, bundles libz3.so) is **not installable**:
  `pypi.org` API responds but the wheel download from `files.pythonhosted.org`
  stalls, so pip never completes.
- `import tilelang` -> 0.1.8; a JIT kernel compiles in ~4 s and runs on
  CC 7.0 (V100) with correct FP16 results.
- PyTorch 2.9.1+cu128, CUDA 12.8 and Triton are untouched.
