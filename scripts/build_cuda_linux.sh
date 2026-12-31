#!/usr/bin/env bash
# Cross-platform Linux x86_64 / aarch64 multi-arch CUDA compute build, PTXAS audit,
# and compute-sanitizer verification script for ooo-engine (Issue #20).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build_cuda}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
CUDA_ARCHS="${CMAKE_CUDA_ARCHITECTURES:-86;89;90;100}"
AUDIT_PTXAS=0
RUN_SANITIZER=0

while [ $# -gt 0 ]; do
    case "$1" in
        --archs)
            shift
            CUDA_ARCHS="$1"
            ;;
        --build-dir)
            shift
            BUILD_DIR="$1"
            ;;
        --audit-ptxas)
            AUDIT_PTXAS=1
            ;;
        --run-sanitizer)
            RUN_SANITIZER=1
            ;;
        -h|--help)
            echo "Usage: $0 [--archs '86;89;90;100'] [--build-dir DIR] [--audit-ptxas] [--run-sanitizer]"
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option: $1" >&2
            exit 2
            ;;
    esac
    shift
done

echo "=== ooo-engine Linux Multi-Arch CUDA Build ==="
echo "Repo Root       : ${REPO_ROOT}"
echo "Build Dir       : ${BUILD_DIR}"
echo "Build Type      : ${BUILD_TYPE}"
echo "CUDA Archs      : ${CUDA_ARCHS}"
echo "Host Arch       : $(uname -m)"
echo "PTXAS Audit     : ${AUDIT_PTXAS}"
echo "ComputeSanitizer: ${RUN_SANITIZER}"

if ! command -v cmake >/dev/null 2>&1; then
    echo "ERROR: cmake not found on PATH (CMake 3.22+ required)." >&2
    exit 1
fi

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found on PATH. Install NVIDIA CUDA Toolkit and export PATH/CUDA_HOME." >&2
    exit 1
fi

echo ""
echo "[1/5] Checking NVCC toolchain..."
nvcc --version

JOBS="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"

CMAKE_EXTRA_ARGS=()
if [ "${AUDIT_PTXAS}" -eq 1 ]; then
    CMAKE_EXTRA_ARGS+=("-DCMAKE_CUDA_FLAGS=--ptxas-options=-v")
fi

echo ""
echo "[2/5] Configuring CMake with -DOOO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS}..."
cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DOOO_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
    "${CMAKE_EXTRA_ARGS[@]}"

echo ""
echo "[3/5] Building targets: ooo, ooo-cli, ooo-tests (${JOBS} jobs)..."
mkdir -p "${BUILD_DIR}"
PTXAS_LOG="${BUILD_DIR}/ptxas_audit.log"
if [ "${AUDIT_PTXAS}" -eq 1 ]; then
    cmake --build "${BUILD_DIR}" --target ooo ooo-cli ooo-tests -j "${JOBS}" 2>&1 | tee "${PTXAS_LOG}"
    echo ""
    echo "[3b/5] Auditing PTXAS register usage and local-memory spills..."
    REQUIRED_SM_ARCHS="$(echo "${CUDA_ARCHS}" | tr ';' ',' | sed 's/\([0-9][0-9]*\)/sm_\1/g')"
    python3 "${REPO_ROOT}/scripts/audit_cuda_ptxas.py" \
        --log "${PTXAS_LOG}" \
        --require-zero-spills \
        --required-archs "${REQUIRED_SM_ARCHS}"
else
    cmake --build "${BUILD_DIR}" --target ooo ooo-cli ooo-tests -j "${JOBS}"
fi

echo ""
echo "[4/5] Running CUDA parity and test suite..."
if [ -x "${BUILD_DIR}/ooo-tests" ]; then
    "${BUILD_DIR}/ooo-tests" Issue20_
    "${BUILD_DIR}/ooo-tests" Issue16_
    "${BUILD_DIR}/ooo-tests" P4_
    "${BUILD_DIR}/ooo-tests" CudaDirectRender_
fi

if [ "${RUN_SANITIZER}" -eq 1 ]; then
    echo ""
    echo "[5/5] Running NVIDIA compute-sanitizer (memcheck + racecheck)..."
    if ! command -v compute-sanitizer >/dev/null 2>&1; then
        echo "ERROR: compute-sanitizer not found on PATH." >&2
        exit 1
    fi
    for suite in Issue20_ Issue16_ P4_; do
        compute-sanitizer --tool memcheck --error-exitcode 1 \
            "${BUILD_DIR}/ooo-tests" "${suite}" 2>&1 | tee "${BUILD_DIR}/sanitizer_memcheck_${suite}.log"
        compute-sanitizer --tool racecheck --error-exitcode 1 \
            "${BUILD_DIR}/ooo-tests" "${suite}" 2>&1 | tee "${BUILD_DIR}/sanitizer_racecheck_${suite}.log"
    done
else
    echo ""
    echo "[5/5] Skipping compute-sanitizer (pass --run-sanitizer to enable memcheck/racecheck)."
fi

echo ""
echo "Linux multi-arch CUDA build & tests completed successfully."
