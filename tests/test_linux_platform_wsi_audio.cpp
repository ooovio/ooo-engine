#include "test_framework.h"

#include "ooo/audio.h"
#include "ooo/rhi_vulkan.h"
#include "ooo/window.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

struct MockLinuxWsiState {
    uint32_t wayland_calls = 0;
    uint32_t xlib_calls = 0;
    ooo::VioVkStructureType last_stype = 0;
    void* last_display = nullptr;
    void* last_surface = nullptr;
    unsigned long last_x11_window = 0;
};

MockLinuxWsiState* g_mock_wsi = nullptr;

ooo::VioVkResult MockCreateWaylandSurface(ooo::VioVkInstance /*inst*/,
                                             const ooo::VioVkWaylandSurfaceCreateInfoKHR* ci,
                                             const void* /*alloc*/,
                                             ooo::VioVkSurfaceKHR* out_surf) {
    if (!g_mock_wsi || !ci || !out_surf) return -1;
    ++g_mock_wsi->wayland_calls;
    g_mock_wsi->last_stype = ci->sType;
    g_mock_wsi->last_display = ci->display;
    g_mock_wsi->last_surface = ci->surface;
    *out_surf = 0x15A11A01ULL;
    return ooo::VIO_VK_SUCCESS;
}

ooo::VioVkResult MockCreateXlibSurface(ooo::VioVkInstance /*inst*/,
                                          const ooo::VioVkXlibSurfaceCreateInfoKHR* ci,
                                          const void* /*alloc*/,
                                          ooo::VioVkSurfaceKHR* out_surf) {
    if (!g_mock_wsi || !ci || !out_surf) return -1;
    ++g_mock_wsi->xlib_calls;
    g_mock_wsi->last_stype = ci->sType;
    g_mock_wsi->last_display = ci->dpy;
    g_mock_wsi->last_x11_window = ci->window;
    *out_surf = 0x15B22B02ULL;
    return ooo::VIO_VK_SUCCESS;
}

} // namespace

// ============================================================================
// Issue #15: Linux Vulkan WSI Surface Dispatch & PipeWire/PulseAudio/ALSA Tests
// ============================================================================

OOO_TEST(Issue15_LinuxVulkanWaylandAndXlibSurfaceDispatch) {
    MockLinuxWsiState st{};
    g_mock_wsi = &st;

    ooo::FVulkanDispatchTable fn{};
    fn.vkCreateWaylandSurfaceKHR = &MockCreateWaylandSurface;
    fn.vkCreateXlibSurfaceKHR = &MockCreateXlibSurface;

    int dummy_inst = 1;
    int dummy_display = 2;
    int dummy_wl_surface = 3;

    // 1. Wayland surface dispatch
    ooo::LinuxNativeWindowHandle wl{};
    wl.backend = ooo::ELinuxDisplayBackend::Wayland;
    wl.display = &dummy_display;
    wl.surface = &dummy_wl_surface;

    ooo::VioVkSurfaceKHR surf = ooo::VIO_VK_NULL_HANDLE;
    CHECK_EQ(ooo::CreateLinuxVulkanSurface(fn, &dummy_inst, wl, &surf), ooo::VIO_VK_SUCCESS);
    CHECK_EQ(surf, 0x15A11A01ULL);
    CHECK_EQ(st.wayland_calls, 1u);
    CHECK_EQ(st.last_stype, 1000006000u);
    CHECK_EQ(st.last_display, static_cast<void*>(&dummy_display));
    CHECK_EQ(st.last_surface, static_cast<void*>(&dummy_wl_surface));

    // 2. Xlib surface dispatch
    ooo::LinuxNativeWindowHandle xl{};
    xl.backend = ooo::ELinuxDisplayBackend::Xlib;
    xl.display = &dummy_display;
    xl.x11_window = 0x00400007ULL;

    surf = ooo::VIO_VK_NULL_HANDLE;
    CHECK_EQ(ooo::CreateLinuxVulkanSurface(fn, &dummy_inst, xl, &surf), ooo::VIO_VK_SUCCESS);
    CHECK_EQ(surf, 0x15B22B02ULL);
    CHECK_EQ(st.xlib_calls, 1u);
    CHECK_EQ(st.last_stype, 1000004000u);
    CHECK_EQ(st.last_display, static_cast<void*>(&dummy_display));
    CHECK_EQ(st.last_x11_window, static_cast<unsigned long>(0x00400007ULL));

    // 3. Reject invalid magic, null handles, and headless handles
    ooo::LinuxNativeWindowHandle bad_magic = wl;
    bad_magic.magic = 0xDEADBEEFu;
    CHECK(ooo::CreateLinuxVulkanSurface(fn, &dummy_inst, bad_magic, &surf) != ooo::VIO_VK_SUCCESS);

    ooo::LinuxNativeWindowHandle null_wl = wl;
    null_wl.surface = nullptr;
    CHECK(ooo::CreateLinuxVulkanSurface(fn, &dummy_inst, null_wl, &surf) != ooo::VIO_VK_SUCCESS);

    ooo::LinuxNativeWindowHandle zero_x11 = xl;
    zero_x11.x11_window = 0u;
    CHECK(ooo::CreateLinuxVulkanSurface(fn, &dummy_inst, zero_x11, &surf) != ooo::VIO_VK_SUCCESS);

    ooo::LinuxNativeWindowHandle headless{};
    CHECK(ooo::CreateLinuxVulkanSurface(fn, &dummy_inst, headless, &surf) != ooo::VIO_VK_SUCCESS);

    g_mock_wsi = nullptr;
}

OOO_TEST(Issue15_AudioBackendEnumerationAndPipeWireMixContract) {
    const auto backends = ooo::AudioEngine::QueryAvailableBackends();
    bool saw_null = false;
    bool saw_pipewire = false;
    for (const auto& b : backends) {
        CHECK_EQ(b.sample_rate, 48000);
        CHECK_EQ(b.channels, 2);
        if (b.backend == ooo::EVioAudioBackend::Null) {
            saw_null = true;
            CHECK(b.available);
        }
        if (b.backend == ooo::EVioAudioBackend::PipeWireALSA) {
            saw_pipewire = true;
            CHECK(!b.name.empty());
        }
    }
    CHECK(saw_null);
    CHECK(saw_pipewire);

    // Exercise exact 512-frame 48 kHz stereo float32 block mix path fed to PipeWire/PulseAudio/ALSA
    auto& audio = ooo::AudioEngine::Get();
    audio.StopAll();
    audio.SetMasterVolume(1.0f);

    std::vector<float> sine(1024u, 0.0f);
    for (size_t i = 0; i < sine.size(); ++i) {
        sine[i] = 0.5f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 48000.0f);
    }
    const ooo::Uuid7 vid = audio.PlayPCM2D(sine, 48000, 1, 0.8f, 1.0f, false);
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

OOO_TEST(Issue15_VulkanShaderParityAndDeviceInfoContract) {
    std::string report;
    CHECK(ooo::ValidateVulkanShaderParity(&report));
    const ooo::VulkanDeviceInfo info = ooo::QueryVulkanDeviceInfo();
    if (info.available) {
        CHECK(!info.device_name.empty());
        CHECK(info.api_version_major >= 1u);
    }
}

OOO_TEST(Issue15_LinuxNativeWindowHeadlessFallbackAndDiagnostics) {
    ooo::PlatformWindow win;
    CHECK(win.Create("ooo-engine Issue15 Test", 640, 360, true));
    CHECK_EQ(win.Width(), 640);
    CHECK_EQ(win.Height(), 360);
    CHECK(!win.ShouldClose());
    CHECK(win.GetNativeHandle() == nullptr);

    APlayerController pc;
    win.PumpEvents(&pc);
    CHECK_EQ(pc.ViewportWidth, 640);
    CHECK_EQ(pc.ViewportHeight, 360);

    const ooo::PlatformInputDiagnostics diag = win.GetInputDiagnostics();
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
