#!/usr/bin/env bash
# Cross-platform Linux x86_64 / aarch64 CUDA compute build & test script for ooovio-engine.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
CUDA_ARCHS="${CMAKE_CUDA_ARCHITECTURES:-75;80;86;89;90}"

echo "=== ooovio-engine Linux CUDA Build ==="
echo "Repo Root  : ${REPO_ROOT}"
echo "Build Dir  : ${BUILD_DIR}"
echo "Build Type : ${BUILD_TYPE}"
echo "Host Arch  : $(uname -m)"

if ! command -v cmake >/dev/null 2>&1; then
    echo "ERROR: cmake not found on PATH (CMake 3.22+ required)." >&2
    exit 1
fi

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found on PATH. Install NVIDIA CUDA Toolkit and export PATH/CUDA_HOME." >&2
    exit 1
fi

echo ""
echo "[1/4] Checking NVCC toolchain..."
nvcc --version

JOBS="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"

echo ""
echo "[2/4] Configuring CMake with -DOOOVIO_ENABLE_CUDA=ON..."
cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DOOOVIO_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}"

echo ""
echo "[3/4] Building targets: ooovio, ooovio-cli, ooovio-tests (${JOBS} jobs)..."
cmake --build "${BUILD_DIR}" --target ooovio ooovio-cli ooovio-tests -j "${JOBS}"

echo ""
echo "[4/4] Running test suite..."
"${BUILD_DIR}/ooovio" test
if [ -x "${BUILD_DIR}/ooovio-tests" ]; then
    "${BUILD_DIR}/ooovio-tests"
fi

echo ""
echo "Linux CUDA build & tests completed successfully."
