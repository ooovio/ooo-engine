#include "test_framework.h"

#include "ooo/audio.h"
#include "ooo/rhi_vulkan.h"
#include "ooo/window.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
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

OOO_TEST(Issue15_LinuxLiveX11WaylandAudioAndVulkanRender) {
#if defined(_WIN32) || defined(__APPLE__)
    OOO_SKIP_TEST("Linux-only live X11/Wayland/PulseAudio/Vulkan 1.3 test");
#else
    const char* wl_env = std::getenv("WAYLAND_DISPLAY");
    const char* x11_env = std::getenv("DISPLAY");
    const bool has_wl = (wl_env && wl_env[0] != '\0');
    const bool has_x11 = (x11_env && x11_env[0] != '\0');
    const ooo::VulkanDeviceInfo vk_info = ooo::QueryVulkanDeviceInfo();
    const bool has_vk = vk_info.available;

    bool tested_any = false;
    std::string tested_wsi = "none";
    bool tested_audio = false;
    std::string tested_vk = "none";

    // 1. Live Wayland or X11 window creation, native handle check, diagnostics & event pump
    if (has_wl || has_x11) {
        ooo::PlatformWindow win;
        CHECK(win.Create("ooo-engine Live Linux WSI", 640, 360, false));
        void* raw = win.GetNativeHandle();
        CHECK(raw != nullptr);
        if (raw) {
            const auto* h = static_cast<const ooo::LinuxNativeWindowHandle*>(raw);
            CHECK_EQ(h->magic, ooo::LinuxNativeWindowHandle::kMagic);
            CHECK(h->display != nullptr);
            if (h->backend == ooo::ELinuxDisplayBackend::Wayland) {
                CHECK(h->surface != nullptr);
                tested_wsi = "wayland";
            } else if (h->backend == ooo::ELinuxDisplayBackend::Xlib) {
                CHECK(h->x11_window != 0u);
                tested_wsi = "xlib";
            } else {
                CHECK(false);
            }
            const ooo::PlatformInputDiagnostics diag = win.GetInputDiagnostics();
            CHECK(diag.raw_mouse_registered);
            CHECK(diag.raw_keyboard_registered);
            APlayerController pc;
            win.PumpEvents(&pc);
            CHECK_EQ(pc.ViewportWidth, 640);
            CHECK_EQ(pc.ViewportHeight, 360);
            tested_any = true;
        }
        win.Destroy();
        CHECK(win.GetNativeHandle() == nullptr);
        CHECK(win.ShouldClose());
    }

    // 2. Live PipeWire/PulseAudio/ALSA 48 kHz output streaming check
    {
        const auto backends = ooo::AudioEngine::QueryAvailableBackends();
        bool audio_lib = false;
        for (const auto& b : backends) {
            if (b.backend == ooo::EVioAudioBackend::PipeWireALSA && b.available) {
                audio_lib = true;
                break;
            }
        }
        if (audio_lib) {
            auto& audio = ooo::AudioEngine::Get();
            const float prev_master_vol = audio.GetMasterVolume();
            audio.StopAll();
            audio.SetMasterVolume(0.25f);
            if (audio.SelectBackend(ooo::EVioAudioBackend::PipeWireALSA) && audio.StartOutputDevice()) {
                std::vector<float> tone(4800u, 0.0f);
                for (size_t i = 0; i < tone.size(); ++i) {
                    tone[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 48000.0f);
                }
                const ooo::Uuid7 vid = audio.PlayPCM2D(tone, 48000, 1, 0.5f, 1.0f, false);
                CHECK(vid.IsValid());
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                audio.StopVoice(vid);
                audio.StopOutputDevice();
                tested_audio = true;
                tested_any = true;
            }
            audio.StopAll();
            audio.SetMasterVolume(prev_master_vol);
            CHECK(audio.SelectBackend(ooo::EVioAudioBackend::Null));
        }
    }

    // 3. Live Linux Vulkan 1.3 headless frame render & RGBA8 readback
    if (has_vk) {
        auto rhi = ooo::CreateVulkanRHIDevice();
        CHECK(rhi != nullptr);
        CHECK(rhi->Initialize(320, 180, true, nullptr));

        std::vector<ooo::GpuVertex> qv(4);
        const float qp[4][3] = {{-0.8f, -0.8f, 0.0f}, {0.8f, -0.8f, 0.0f}, {0.8f, 0.8f, 0.0f}, {-0.8f, 0.8f, 0.0f}};
        for (int i = 0; i < 4; ++i) {
            qv[i].pos[0] = qp[i][0]; qv[i].pos[1] = qp[i][1]; qv[i].pos[2] = qp[i][2];
            qv[i].normal[2] = ooo::PackSNorm16(1.0f);
            qv[i].color[0] = 220; qv[i].color[1] = 160; qv[i].color[2] = 90; qv[i].color[3] = 255;
        }
        const std::vector<uint32_t> qi = {0u, 1u, 2u, 0u, 2u, 3u};
        ooo::RenderDrawItem item{};
        item.mesh_id = ooo::Uuid7::New();
        item.uniforms.model = ooo::MakeModelMatrix(FTransform::Identity);
        item.uniforms.base_color[0] = 0.86f; item.uniforms.base_color[1] = 0.62f;
        item.uniforms.base_color[2] = 0.35f; item.uniforms.base_color[3] = 1.0f;
        item.uniforms.material_params[0] = 0.5f;
        item.vertices = qv.data();
        item.vertex_count = 4u;
        item.indices = qi.data();
        item.index_count = 6u;
        item.cast_shadow = false;
        item.in_shadow_range = false;

        ooo::GpuFrameConstants fc{};
        fc.view_proj = ooo::MakeModelMatrix(FTransform::Identity);
        fc.camera_pos[2] = 300.0f;
        fc.sun_dir[0] = 0.4f; fc.sun_dir[1] = 0.3f; fc.sun_dir[2] = 0.86f; fc.sun_dir[3] = 3.0f;
        fc.sun_color[0] = 1.0f; fc.sun_color[1] = 0.96f; fc.sun_color[2] = 0.90f; fc.sun_color[3] = 1.0f;
        fc.sky_color[0] = 0.4f; fc.sky_color[1] = 0.6f; fc.sky_color[2] = 0.9f; fc.sky_color[3] = 1.0f;
        fc.scene_tint[0] = 1.0f; fc.scene_tint[1] = 1.0f; fc.scene_tint[2] = 1.0f; fc.scene_tint[3] = 1.0f;

        CHECK(rhi->RenderFrame(fc, {item}, {}, nullptr));
        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        CHECK(rhi->ReadbackColorRGBA8(rgba, rw, rh));
        CHECK_EQ(rw, 320);
        CHECK_EQ(rh, 180);
        CHECK_EQ(rgba.size(), static_cast<size_t>(320u * 180u * 4u));
        uint64_t luma_sum = 0;
        for (size_t i = 0; i < rgba.size(); i += 4u) {
            luma_sum += rgba[i] + rgba[i + 1] + rgba[i + 2];
        }
        CHECK(luma_sum > 0u);
        rhi->Shutdown();
        tested_vk = vk_info.device_name;
        tested_any = true;
    }

    if (!tested_any) {
        OOO_SKIP_TEST("No live Linux display server (DISPLAY/WAYLAND_DISPLAY) or Vulkan ICD available");
    }
    std::printf("  [Issue15 Live Linux] wsi=%s audio=%d vulkan=%s\n",
                tested_wsi.c_str(), tested_audio ? 1 : 0, tested_vk.c_str());
#endif
}
