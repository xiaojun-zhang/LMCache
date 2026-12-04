#!/bin/bash
# Build the LMCache Intel XPU/SYCL wheel.
#
# Runs inside an Intel oneAPI build image. No GPU is required to compile.
# Produces a manylinux-tagged wheel in /work/LMCache/dist that excludes torch
# and oneAPI/SYCL runtime libs (bound at runtime by the host XPU image).
#
# Env (set by workflow, with sensible defaults for local runs):
#   PYTHON                     runtime interpreter (default python3 on PATH)
#   TORCH_XPU_SPEC             pip torch spec      (default detected from preinstalled torch)
#   TORCH_XPU_INDEX            torch wheel index   (default xpu index)
#   SKIP_AUDITWHEEL_REPAIR     1 to explicitly skip repair (default 0)
#   SETUPTOOLS_SCM_PRETEND_VERSION wheel version   (default 0.0.0.dev0)
set -euxo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

source_oneapi_environment() {
    export OCL_ICD_FILENAMES="${OCL_ICD_FILENAMES:-}"
    # oneAPI setvars can trip over unset optional vars in some images.
    set +u
    # shellcheck disable=SC1091
    source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
    set -u
}

# Use the runtime environment, not a versioned system Python outside its venv.
PY="$(command -v "${PYTHON:-python3}")"
INSTALLED_TORCH="$("$PY" -c 'import torch; print(torch.__version__)')"

TORCH_XPU_SPEC="${TORCH_XPU_SPEC:-torch==$INSTALLED_TORCH}"
TORCH_XPU_INDEX="${TORCH_XPU_INDEX:-https://download.pytorch.org/whl/xpu}"

export SETUPTOOLS_SCM_PRETEND_VERSION="${SETUPTOOLS_SCM_PRETEND_VERSION:-0.0.0.dev0}"
export MAX_JOBS="${MAX_JOBS:-$(nproc)}"

# The repo is bind-mounted from the CI runner (owned by a non-root UID) while
# this container runs as root, so git refuses to operate on it. setup.py's
# version/git introspection runs during the wheel build, so mark it safe.
git config --global --add safe.directory /work/LMCache

# oneAPI toolchain env for icpx/dpcpp.
if [[ -f /opt/intel/oneapi/setvars.sh ]]; then
    source_oneapi_environment
fi

# vLLM runtime images supply SYCL libraries without the compiler. Match that
# runtime instead of installing a newer compiler with different libraries.
if ! command -v icpx >/dev/null 2>&1; then
    PYTHON="$PY" bash \
        "${SCRIPT_DIR}/../../.buildkite/k3_tests/xpu/install_xpu_dpcpp_compiler.sh"
    source_oneapi_environment
fi

"$PY" --version
icpx --version

# Build against XPU torch; ABI compatibility is keyed to this torch minor.
REQUESTED_TORCH="${TORCH_XPU_SPEC#torch==}"
if [[ "$INSTALLED_TORCH" != "$REQUESTED_TORCH" ]]; then
    "$PY" -m pip install --no-cache-dir "${TORCH_XPU_SPEC}" --index-url "${TORCH_XPU_INDEX}"
fi

"$PY" -m pip install --no-cache-dir \
    ninja "setuptools>=77.0.3,<81.0.0" setuptools_scm grpcio==1.78.0 grpcio-tools==1.78.0 wheel pybind11 auditwheel patchelf
"$PY" -c 'import torch; print("BUILD TORCH:", torch.__version__, "xpu:", hasattr(torch, "xpu"), "cxx11abi:", torch._C._GLIBCXX_USE_CXX11_ABI)'

cd /work/LMCache
rm -rf build dist dist_xpu

export BUILD_WITH_SYCL=1
"$PY" setup.py bdist_wheel --dist-dir=dist_xpu

PYTHON="$PY" bash "$SCRIPT_DIR/repair_xpu_wheel.sh" dist_xpu/*.whl dist

echo "=== final XPU wheel ==="
ls -la /work/LMCache/dist/
echo "Install hint (runtime image): docker run --rm --shm-size=4g -v /path/to/LMCache:/work/LMCache --entrypoint bash <xpu-runtime-image> -lc 'python3 -m pip install --no-deps /work/LMCache/dist/*.whl'"
