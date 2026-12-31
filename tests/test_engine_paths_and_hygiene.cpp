#include "test_framework.h"

#include "ooovio/engine_paths.h"

#include <cstdlib>
#include <filesystem>
#include <string>

#if defined(OOOVIO_SOURCE_DIR)
#error "OOOVIO_SOURCE_DIR must not be defined; use ooovio::ResolveEngineRootPath() at runtime (Issue #32)"
#endif

// ============================================================================
// Issue #32: Runtime Engine Root Resolution & Zero Baked Build-Machine Paths
// ============================================================================

OOOVIO_TEST(Issue32_RuntimeEngineRootLocatorAndEnvOverride) {
    namespace fs = std::filesystem;
    std::error_code ec;

    const fs::path root = ooovio::ResolveEngineRootPath();
    CHECK(!root.empty());
    CHECK(fs::is_directory(root / "include" / "ooovio", ec));
    CHECK(fs::is_directory(root / "src" / "rhi", ec));

    const std::string metal_shader =
        ooovio::ResolveEngineFilePath("src/rhi/metal/shaders/ooovio_metal.metal");
    CHECK(fs::is_regular_file(metal_shader, ec));

    const std::string vk_shader =
        ooovio::ResolveEngineFilePath("src/rhi/vulkan/shaders/ooovio_vulkan.glsl");
    CHECK(fs::is_regular_file(vk_shader, ec));

    const std::string dx12_shader =
        ooovio::ResolveEngineFilePath("src/rhi/dx12/shaders/ooovio_dx12.hlsl");
    CHECK(fs::is_regular_file(dx12_shader, ec));

    const fs::path cli_path(ooovio::ResolveEngineCliBinaryPath());
    CHECK(!cli_path.empty());
#ifdef _WIN32
    CHECK_EQ(cli_path.filename().string(), std::string("ooo.exe"));
#else
    CHECK_EQ(cli_path.filename().string(), std::string("ooo"));
#endif

    // Verify OOOVIO_ENGINE_ROOT environment override works and restores cleanly
    const fs::path tmp_dir = fs::temp_directory_path(ec) / "ooovio_issue32_root_override";
    fs::create_directories(tmp_dir, ec);
    const char* prev_env = std::getenv("OOOVIO_ENGINE_ROOT");
    const std::string prev_str = prev_env ? std::string(prev_env) : std::string();
#ifdef _WIN32
    _putenv_s("OOOVIO_ENGINE_ROOT", tmp_dir.string().c_str());
#else
    setenv("OOOVIO_ENGINE_ROOT", tmp_dir.string().c_str(), 1);
#endif
    const fs::path overridden = ooovio::ResolveEngineRootPath();
    CHECK_EQ(overridden.lexically_normal(), fs::absolute(tmp_dir, ec).lexically_normal());
#ifdef _WIN32
    _putenv_s("OOOVIO_ENGINE_ROOT", prev_str.c_str());
#else
    if (prev_env) {
        setenv("OOOVIO_ENGINE_ROOT", prev_str.c_str(), 1);
    } else {
        unsetenv("OOOVIO_ENGINE_ROOT");
    }
#endif
    fs::remove_all(tmp_dir, ec);
}
