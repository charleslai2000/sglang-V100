#!/usr/bin/env bash
# Make TileLang 0.1.8 loadable on this V100 host.
#
# TileLang's `_ffi_api` dlopens the bare name "libz3.so", but distro packages
# ship only the versioned `libz3.so.4`, so `import tilelang` failed with
# "libz3.so: cannot open shared object file" even though Z3 was installed.
#
# z3-solver==4.15.4.0 from PyPI is preferred (it bundles libz3.so), but
# files.pythonhosted.org stalls on this host (pypi.org's API answers, the
# wheel download does not), so the distro package is used instead. Verified
# working: tilelang 0.1.8 imports, compiles and executes a kernel on CC 7.0.
set -euo pipefail

if ! dpkg -l libz3-4 >/dev/null 2>&1; then
  sudo apt-get install -y --no-install-recommends libz3-4
fi
# Provide the unversioned soname TileLang asks for.
if [ ! -e /usr/local/lib/libz3.so ]; then
  sudo ln -sf /lib/x86_64-linux-gnu/libz3.so.4 /usr/local/lib/libz3.so
  sudo ldconfig
fi

python - <<'PY'
import tilelang
print("tilelang", tilelang.__version__, "importable")
PY
ldd "$(python -c 'import tilelang, os; print(os.path.dirname(tilelang.__file__))')/_ffi_api"*.so 2>/dev/null \
  | grep -i z3 || true
