#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ooovio {
class IRHIDevice;
enum class RHIBackendPreference : uint8_t;
} // namespace ooovio

namespace ooovio_test {

// Creates the host-native hardware RHI device for cross-platform parity tests:
// Metal 3 on macOS, DirectX 12 SM 6.5 on Windows, nullptr elsewhere.
std::unique_ptr<ooovio::IRHIDevice> CreatePlatformTestRHIDevice();

// Returns the platform-native backend preference (Metal3 on macOS, Auto elsewhere).
ooovio::RHIBackendPreference PlatformTestBackendPref();

// Returns true when OOOVIO_REQUIRE_GPU=1 is set (GPU skips become hard failures).
bool RequireLiveGpu();

// Probes once whether CreatePlatformTestRHIDevice() can initialize headless on this host.
bool HasLivePlatformGpu();

// Returns true when a live hardware (non-WARP) platform GPU is available.
bool HasLiveHardwareGpu();

// Returns true when QueryVulkanDeviceInfo() reports an available Vulkan device.
bool HasLiveVulkanHardware();

// Returns the absolute path to the running `ooovio-tests` binary.
std::string CurrentTestBinaryPath();

// Returns the absolute path to the sibling `ooovio` / `ooovio.exe` CLI binary.
std::string EngineCliBinaryPath();

// Launches sibling `ooovio` CLI in MCP headless mode and exchanges JSON-RPC lines.
// Uses CreateProcessA + anonymous pipes on Windows and fork/pipe/execl on POSIX.
bool RunMcpSubprocess(const std::vector<std::string>& requests,
                      std::vector<std::string>& out_lines,
                      int width = 960,
                      int height = 540);

} // namespace ooovio_test

#define OOOVIO_SKIP_IF_NO_PLATFORM_GPU(Tag)                                              \
    do {                                                                                 \
        if (!::ooovio_test::HasLivePlatformGpu()) {                                      \
            if (::ooovio_test::RequireLiveGpu()) {                                       \
                CHECK(false);                                                            \
                return;                                                                  \
            }                                                                            \
            OOOVIO_SKIP_TEST(std::string(Tag) + ": no live platform GPU on host");       \
        }                                                                                \
    } while (0)

#define OOOVIO_SKIP_IF_NO_VULKAN_GPU(Tag)                                                \
    do {                                                                                 \
        if (!::ooovio_test::HasLiveVulkanHardware()) {                                   \
            if (::ooovio_test::RequireLiveGpu()) {                                       \
                CHECK(false);                                                            \
                return;                                                                  \
            }                                                                            \
            OOOVIO_SKIP_TEST(std::string(Tag) + ": no live Vulkan GPU on host");         \
        }                                                                                \
    } while (0)
