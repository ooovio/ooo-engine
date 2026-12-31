#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ooo {
class IRHIDevice;
enum class RHIBackendPreference : uint8_t;
} // namespace ooo

namespace ooo_test {

// Creates the host-native hardware RHI device for cross-platform parity tests:
// Metal 3 on macOS, DirectX 12 SM 6.5 on Windows, nullptr elsewhere.
std::unique_ptr<ooo::IRHIDevice> CreatePlatformTestRHIDevice();

// Returns the platform-native backend preference (Metal3 on macOS, Auto elsewhere).
ooo::RHIBackendPreference PlatformTestBackendPref();

// Returns true when OOO_REQUIRE_GPU=1 is set (GPU skips become hard failures).
bool RequireLiveGpu();

// Probes once whether CreatePlatformTestRHIDevice() can initialize headless on this host.
bool HasLivePlatformGpu();

// Returns true when a live hardware (non-WARP) platform GPU is available.
bool HasLiveHardwareGpu();

// Returns true when QueryVulkanDeviceInfo() reports an available Vulkan device.
bool HasLiveVulkanHardware();

// Returns the absolute path to the running `ooo-tests` binary.
std::string CurrentTestBinaryPath();

// Returns the absolute path to the sibling `ooo` / `ooo.exe` CLI binary.
std::string EngineCliBinaryPath();

// Launches sibling `ooo` CLI in MCP headless mode and exchanges JSON-RPC lines.
// Uses CreateProcessA + anonymous pipes on Windows and fork/pipe/execl on POSIX.
bool RunMcpSubprocess(const std::vector<std::string>& requests,
                      std::vector<std::string>& out_lines,
                      int width = 960,
                      int height = 540);

} // namespace ooo_test

#define OOO_SKIP_IF_NO_PLATFORM_GPU(Tag)                                              \
    do {                                                                                 \
        if (!::ooo_test::HasLivePlatformGpu()) {                                      \
            if (::ooo_test::RequireLiveGpu()) {                                       \
                CHECK(false);                                                            \
                return;                                                                  \
            }                                                                            \
            OOO_SKIP_TEST(std::string(Tag) + ": no live platform GPU on host");       \
        }                                                                                \
    } while (0)

#define OOO_SKIP_IF_NO_VULKAN_GPU(Tag)                                                \
    do {                                                                                 \
        if (!::ooo_test::HasLiveVulkanHardware()) {                                   \
            if (::ooo_test::RequireLiveGpu()) {                                       \
                CHECK(false);                                                            \
                return;                                                                  \
            }                                                                            \
            OOO_SKIP_TEST(std::string(Tag) + ": no live Vulkan GPU on host");         \
        }                                                                                \
    } while (0)
