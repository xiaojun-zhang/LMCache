#!/bin/bash
# Leave PyTorch and SYCL runtime libraries to the environment loading the wheel.
set -euo pipefail
shopt -s nullglob

wheel="$1"
dest_dir="$2"
python_bin="${PYTHON:-python3}"

if [[ "${SKIP_AUDITWHEEL_REPAIR:-0}" == "1" ]]; then
    mkdir -p "$dest_dir"
    cp "$wheel" "$dest_dir/"
else
    "$python_bin" -m auditwheel repair \
        --plat manylinux_2_35_x86_64 \
        --exclude 'libtorch*.so*' \
        --exclude 'libc10*.so*' \
        --exclude 'libsycl.so*' \
        --exclude 'libze_loader.so*' \
        --exclude 'libur_loader.so*' \
        --exclude 'libOpenCL.so*' \
        --exclude 'libiomp5.so*' \
        --exclude 'libtbb.so*' \
        --exclude 'libmkl_sycl*.so*' \
        --exclude 'libmkl_intel_ilp64.so*' \
        --exclude 'libmkl_intel_lp64.so*' \
        --exclude 'libmkl_core.so*' \
        --exclude 'libsvml.so*' \
        --exclude 'libimf.so*' \
        --exclude 'libirng.so*' \
        --exclude 'libintlc.so*' \
        -w "$dest_dir" "$wheel"
fi

wheels=("$dest_dir"/*.whl)
if (( ${#wheels[@]} != 1 )); then
    echo "Expected one wheel after repair in $dest_dir." >&2
    exit 1
fi
unpacked="$(mktemp -d)"
trap 'rm -rf "$unpacked"' EXIT
"$python_bin" -m zipfile -e "${wheels[0]}" "$unpacked"

xpu_ops=("$unpacked"/lmcache/xpu_ops*.so)
if (( ${#xpu_ops[@]} != 1 )); then
    echo "Expected one compiled lmcache.xpu_ops extension." >&2
    exit 1
fi
readelf -SW "${xpu_ops[0]}" | grep -E '(__CLANG_OFFLOAD_BUNDLE__sycl-|\.llvm\.offloading)'
readelf -d "${xpu_ops[0]}" | grep NEEDED

# All extensions use -no-intel-lib so the wheel can use the Intel runtime
# libraries provided by the host's intel-cmplr-lib-rt package when needed.
intel_compiler_libs='lib(svml|imf|irng|intlc)'
if find "$unpacked" -path '*lmcache.libs*' -name 'lib*.so*' | grep -E "$intel_compiler_libs"; then
    echo "Intel compiler runtime libraries were vendored into the wheel." >&2
    exit 1
fi
if find "$unpacked" -name '*.so' -exec readelf -d {} + | grep NEEDED | grep -E "$intel_compiler_libs"; then
    echo "An extension links against the Intel compiler runtime." >&2
    exit 1
fi
