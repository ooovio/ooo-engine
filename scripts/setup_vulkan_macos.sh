#!/usr/bin/env bash
# Reproducible macOS Vulkan 1.3 (MoltenVK + Vulkan Loader + glslangValidator) local setup.
# Populates third_party/vulkan/ (gitignored) from Homebrew or an installed Vulkan SDK.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEST="${REPO_ROOT}/third_party/vulkan"

mkdir -p "${DEST}/bin" "${DEST}/lib" "${DEST}/share/vulkan/icd.d"

copy_if_exists() {
    local src="$1"
    local dst="$2"
    if [ -e "${src}" ]; then
        cp -a "${src}" "${dst}"
        return 0
    fi
    return 1
}

if [ -n "${VULKAN_SDK:-}" ] && [ -d "${VULKAN_SDK}" ]; then
    echo "Using VULKAN_SDK=${VULKAN_SDK}"
    copy_if_exists "${VULKAN_SDK}/bin/glslangValidator" "${DEST}/bin/" || true
    copy_if_exists "${VULKAN_SDK}/bin/glslang" "${DEST}/bin/" || true
    cp -a "${VULKAN_SDK}/lib"/libvulkan*.dylib "${DEST}/lib/" 2>/dev/null || true
    cp -a "${VULKAN_SDK}/lib"/libMoltenVK*.dylib "${DEST}/lib/" 2>/dev/null || true
elif command -v brew >/dev/null 2>&1; then
    BREW_PREFIX="$(brew --prefix)"
    echo "Checking Homebrew packages (molten-vk, vulkan-loader, glslang)..."
    for pkg in molten-vk vulkan-loader glslang; do
        if ! brew list --formula "${pkg}" >/dev/null 2>&1; then
            echo "Installing ${pkg} via Homebrew..."
            brew install "${pkg}"
        fi
    done
    cp -a "${BREW_PREFIX}/opt/molten-vk/lib"/libMoltenVK*.dylib "${DEST}/lib/"
    cp -a "${BREW_PREFIX}/opt/vulkan-loader/lib"/libvulkan*.dylib "${DEST}/lib/"
    cp -a "${BREW_PREFIX}/opt/glslang/bin"/glslang* "${DEST}/bin/"
    cp -a "${BREW_PREFIX}/opt/glslang/lib"/libglslang*.dylib "${DEST}/lib/" 2>/dev/null || true
    cp -a "${BREW_PREFIX}/opt/glslang/lib"/libSPIRV*.dylib "${DEST}/lib/" 2>/dev/null || true
    if [ -d "${BREW_PREFIX}/opt/spirv-tools/lib" ]; then
        cp -a "${BREW_PREFIX}/opt/spirv-tools/lib"/libSPIRV-Tools*.dylib "${DEST}/lib/" 2>/dev/null || true
    fi
else
    echo "ERROR: Neither VULKAN_SDK nor Homebrew (brew) was found." >&2
    echo "Install Homebrew (https://brew.sh) or LunarG Vulkan SDK and re-run." >&2
    exit 1
fi

cat > "${DEST}/share/vulkan/icd.d/MoltenVK_icd.json" <<'EOF'
{
  "file_format_version": "1.0.0",
  "ICD": {
    "library_path": "../../../lib/libMoltenVK.dylib",
    "api_version": "1.4.0",
    "is_portability_driver": true
  }
}
EOF

echo "Vulkan 1.3 (MoltenVK + glslang) installed into ${DEST}"
