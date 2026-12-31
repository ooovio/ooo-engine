#include "ooovio/engine_paths.h"

#include <cstdlib>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#else
#include <unistd.h>
#endif

namespace ooovio {

namespace {

namespace fs = std::filesystem;

bool LooksLikeEngineRoot(const fs::path& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return false;
    const bool has_headers = fs::is_directory(dir / "include" / "ooovio", ec);
    const bool has_rhi = fs::is_directory(dir / "src" / "rhi", ec);
    if (has_headers && has_rhi) return true;
    const bool has_shaders = fs::is_directory(dir / "Shaders", ec);
    return has_headers && has_shaders;
}

fs::path CurrentExecutableDir() {
    std::error_code ec;
#if defined(_WIN32)
    wchar_t buf[MAX_PATH * 4]{};
    const DWORD len = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(std::size(buf)));
    if (len > 0 && len < std::size(buf)) {
        return fs::path(buf).parent_path();
    }
#elif defined(__APPLE__)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            return fs::weakly_canonical(fs::path(buf.c_str()), ec).parent_path();
        }
    }
#else
    char buf[4096]{};
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return fs::path(buf).parent_path();
    }
#endif
    return {};
}

fs::path WalkUpForEngineRoot(fs::path start) {
    for (int depth = 0; depth < 7 && !start.empty(); ++depth) {
        if (LooksLikeEngineRoot(start)) {
            return start.lexically_normal();
        }
        if (!start.has_parent_path() || start.parent_path() == start) break;
        start = start.parent_path();
    }
    return {};
}

} // namespace

fs::path ResolveEngineRootPath() {
    std::error_code ec;
    if (const char* env_root = std::getenv("OOOVIO_ENGINE_ROOT"); env_root && env_root[0] != '\0') {
        fs::path p = fs::absolute(fs::path(env_root), ec).lexically_normal();
        if (fs::is_directory(p, ec)) {
            return p;
        }
    }

    if (fs::path exe_dir = CurrentExecutableDir(); !exe_dir.empty()) {
        if (fs::path found = WalkUpForEngineRoot(exe_dir); !found.empty()) {
            return found;
        }
    }

    if (fs::path cwd = fs::current_path(ec); !cwd.empty()) {
        if (fs::path found = WalkUpForEngineRoot(cwd); !found.empty()) {
            return found;
        }
        return cwd.lexically_normal();
    }

    return fs::path(".");
}

std::string ResolveEngineFilePath(const std::string& relative_path) {
    if (relative_path.empty()) {
        return ResolveEngineRootPath().string();
    }
    return (ResolveEngineRootPath() / fs::path(relative_path)).lexically_normal().string();
}

std::string ResolveEngineCliBinaryPath() {
    std::error_code ec;
#if defined(_WIN32)
    constexpr const char* kBinName = "ooo.exe";
#else
    constexpr const char* kBinName = "ooo";
#endif
    std::vector<fs::path> candidates;
    if (fs::path exe_dir = CurrentExecutableDir(); !exe_dir.empty()) {
        candidates.push_back(exe_dir / kBinName);
    }
    const fs::path root = ResolveEngineRootPath();
    candidates.push_back(root / "build" / kBinName);
    candidates.push_back(root / "build_cmake" / kBinName);
    candidates.push_back(root / "build_cmake" / "Release" / kBinName);
    candidates.push_back(root / "build_dx12" / "Release" / kBinName);
    candidates.push_back(root / "build_dx12_cuda" / "Release" / kBinName);
    candidates.push_back(fs::current_path(ec) / "build" / kBinName);
    candidates.push_back(fs::current_path(ec) / "build_cmake" / kBinName);

    for (const auto& c : candidates) {
        if (fs::is_regular_file(c, ec)) {
            return c.lexically_normal().string();
        }
    }
    return (root / "build" / kBinName).lexically_normal().string();
}

} // namespace ooovio
