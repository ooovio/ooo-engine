#include "test_framework.h"

#include "ooovio/audio.h"
#include "ooovio/rhi_vulkan.h"
#include "ooovio/window.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

struct MockLinuxWsiState {
    uint32_t wayland_calls = 0;
    uint32_t xlib_calls = 0;
    ooovio::VioVkStructureType last_stype = 0;
    void* last_display = nullptr;
    void* last_surface = nullptr;
    unsigned long last_x11_window = 0;
};

MockLinuxWsiState* g_mock_wsi = nullptr;

ooovio::VioVkResult MockCreateWaylandSurface(ooovio::VioVkInstance /*inst*/,
                                             const ooovio::VioVkWaylandSurfaceCreateInfoKHR* ci,
                                             const void* /*alloc*/,
                                             ooovio::VioVkSurfaceKHR* out_surf) {
    if (!g_mock_wsi || !ci || !out_surf) return -1;
    ++g_mock_wsi->wayland_calls;
    g_mock_wsi->last_stype = ci->sType;
    g_mock_wsi->last_display = ci->display;
    g_mock_wsi->last_surface = ci->surface;
    *out_surf = 0x15A11A01ULL;
    return ooovio::VIO_VK_SUCCESS;
}

ooovio::VioVkResult MockCreateXlibSurface(ooovio::VioVkInstance /*inst*/,
                                          const ooovio::VioVkXlibSurfaceCreateInfoKHR* ci,
                                          const void* /*alloc*/,
                                          ooovio::VioVkSurfaceKHR* out_surf) {
    if (!g_mock_wsi || !ci || !out_surf) return -1;
    ++g_mock_wsi->xlib_calls;
    g_mock_wsi->last_stype = ci->sType;
    g_mock_wsi->last_display = ci->dpy;
    g_mock_wsi->last_x11_window = ci->window;
    *out_surf = 0x15B22B02ULL;
    return ooovio::VIO_VK_SUCCESS;
}

} // namespace

// ============================================================================
// Issue #15: Linux Vulkan WSI Surface Dispatch & PipeWire/PulseAudio/ALSA Tests
// ============================================================================

OOOVIO_TEST(Issue15_LinuxVulkanWaylandAndXlibSurfaceDispatch) {
    MockLinuxWsiState st{};
    g_mock_wsi = &st;

    ooovio::FVulkanDispatchTable fn{};
    fn.vkCreateWaylandSurfaceKHR = &MockCreateWaylandSurface;
    fn.vkCreateXlibSurfaceKHR = &MockCreateXlibSurface;

    int dummy_inst = 1;
    int dummy_display = 2;
    int dummy_wl_surface = 3;

    // 1. Wayland surface dispatch
    ooovio::LinuxNativeWindowHandle wl{};
    wl.backend = ooovio::ELinuxDisplayBackend::Wayland;
    wl.display = &dummy_display;
    wl.surface = &dummy_wl_surface;

    ooovio::VioVkSurfaceKHR surf = ooovio::VIO_VK_NULL_HANDLE;
    CHECK_EQ(ooovio::CreateLinuxVulkanSurface(fn, &dummy_inst, wl, &surf), ooovio::VIO_VK_SUCCESS);
    CHECK_EQ(surf, 0x15A11A01ULL);
    CHECK_EQ(st.wayland_calls, 1u);
    CHECK_EQ(st.last_stype, 1000006000u);
    CHECK_EQ(st.last_display, static_cast<void*>(&dummy_display));
    CHECK_EQ(st.last_surface, static_cast<void*>(&dummy_wl_surface));

    // 2. Xlib surface dispatch
    ooovio::LinuxNativeWindowHandle xl{};
    xl.backend = ooovio::ELinuxDisplayBackend::Xlib;
    xl.display = &dummy_display;
    xl.x11_window = 0x00400007ULL;

    surf = ooovio::VIO_VK_NULL_HANDLE;
    CHECK_EQ(ooovio::CreateLinuxVulkanSurface(fn, &dummy_inst, xl, &surf), ooovio::VIO_VK_SUCCESS);
    CHECK_EQ(surf, 0x15B22B02ULL);
    CHECK_EQ(st.xlib_calls, 1u);
    CHECK_EQ(st.last_stype, 1000004000u);
    CHECK_EQ(st.last_display, static_cast<void*>(&dummy_display));
    CHECK_EQ(st.last_x11_window, static_cast<unsigned long>(0x00400007ULL));

    // 3. Reject invalid magic, null handles, and headless handles
    ooovio::LinuxNativeWindowHandle bad_magic = wl;
    bad_magic.magic = 0xDEADBEEFu;
    CHECK(ooovio::CreateLinuxVulkanSurface(fn, &dummy_inst, bad_magic, &surf) != ooovio::VIO_VK_SUCCESS);

    ooovio::LinuxNativeWindowHandle null_wl = wl;
    null_wl.surface = nullptr;
    CHECK(ooovio::CreateLinuxVulkanSurface(fn, &dummy_inst, null_wl, &surf) != ooovio::VIO_VK_SUCCESS);

    ooovio::LinuxNativeWindowHandle zero_x11 = xl;
    zero_x11.x11_window = 0u;
    CHECK(ooovio::CreateLinuxVulkanSurface(fn, &dummy_inst, zero_x11, &surf) != ooovio::VIO_VK_SUCCESS);

    ooovio::LinuxNativeWindowHandle headless{};
    CHECK(ooovio::CreateLinuxVulkanSurface(fn, &dummy_inst, headless, &surf) != ooovio::VIO_VK_SUCCESS);

    g_mock_wsi = nullptr;
}

OOOVIO_TEST(Issue15_AudioBackendEnumerationAndPipeWireMixContract) {
    const auto backends = ooovio::AudioEngine::QueryAvailableBackends();
    bool saw_null = false;
    bool saw_pipewire = false;
    for (const auto& b : backends) {
        CHECK_EQ(b.sample_rate, 48000);
        CHECK_EQ(b.channels, 2);
        if (b.backend == ooovio::EVioAudioBackend::Null) {
            saw_null = true;
            CHECK(b.available);
        }
        if (b.backend == ooovio::EVioAudioBackend::PipeWireALSA) {
            saw_pipewire = true;
            CHECK(!b.name.empty());
        }
    }
    CHECK(saw_null);
    CHECK(saw_pipewire);

    // Exercise exact 512-frame 48 kHz stereo float32 block mix path fed to PipeWire/PulseAudio/ALSA
    auto& audio = ooovio::AudioEngine::Get();
    audio.StopAll();
    audio.SetMasterVolume(1.0f);

    std::vector<float> sine(1024u, 0.0f);
    for (size_t i = 0; i < sine.size(); ++i) {
        sine[i] = 0.5f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 48000.0f);
    }
    const ooovio::Uuid7 vid = audio.PlayPCM2D(sine, 48000, 1, 0.8f, 1.0f, false);
    CHECK(vid.IsValid());

    std::vector<float> stereo(512u * 2u, 0.0f);
    audio.MixBlock(stereo.data(), 512, FVector::ZeroVector, FVector::RightVector);

    double energy = 0.0;
    bool all_finite = true;
    for (float s : stereo) {
        if (!std::isfinite(s)) all_finite = false;
        energy += static_cast<double>(s) * static_cast<double>(s);
    }
    CHECK(all_finite);
    CHECK(energy > 1e-3);
    audio.StopVoice(vid);
}

OOOVIO_TEST(Issue15_VulkanShaderParityAndDeviceInfoContract) {
    std::string report;
    CHECK(ooovio::ValidateVulkanShaderParity(&report));
    const ooovio::VulkanDeviceInfo info = ooovio::QueryVulkanDeviceInfo();
    if (info.available) {
        CHECK(!info.device_name.empty());
        CHECK(info.api_version_major >= 1u);
    }
}

OOOVIO_TEST(Issue15_LinuxNativeWindowHeadlessFallbackAndDiagnostics) {
    ooovio::PlatformWindow win;
    CHECK(win.Create("ooo-engine Issue15 Test", 640, 360, true));
    CHECK_EQ(win.Width(), 640);
    CHECK_EQ(win.Height(), 360);
    CHECK(!win.ShouldClose());
    CHECK(win.GetNativeHandle() == nullptr);

    APlayerController pc;
    win.PumpEvents(&pc);
    CHECK_EQ(pc.ViewportWidth, 640);
    CHECK_EQ(pc.ViewportHeight, 360);

    const ooovio::PlatformInputDiagnostics diag = win.GetInputDiagnostics();
#if !defined(_WIN32) && !defined(__APPLE__)
    CHECK(!diag.xinput_loaded);
    CHECK(!diag.wgi_available);
    CHECK(!diag.raw_mouse_registered);
    CHECK(!diag.raw_keyboard_registered);
#else
    (void)diag;
#endif
    win.Destroy();
    CHECK(win.GetNativeHandle() == nullptr);
#if !defined(_WIN32) && !defined(__APPLE__)
    CHECK(win.ShouldClose());
#endif
}
