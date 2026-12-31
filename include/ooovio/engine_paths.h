#pragma once

#include <filesystem>
#include <string>

namespace ooovio {

// Dynamically resolves the ooo-engine repository/install root at runtime without baking
// build-machine absolute paths into compiled binaries:
//   1. OOOVIO_ENGINE_ROOT environment variable (if set and an existing directory)
//   2. Walk up from the running executable directory looking for include/ooovio + src/rhi
//   3. Walk up from current working directory looking for include/ooovio + src/rhi
//   4. Current working directory fallback
std::filesystem::path ResolveEngineRootPath();

// Resolves a repository-relative path (e.g. "src/rhi/metal/shaders/ooovio_metal.metal")
// against ResolveEngineRootPath().
std::string ResolveEngineFilePath(const std::string& relative_path);

// Resolves the built ooo CLI executable relative to the running executable directory
// or standard build directories under ResolveEngineRootPath().
std::string ResolveEngineCliBinaryPath();

} // namespace ooovio
