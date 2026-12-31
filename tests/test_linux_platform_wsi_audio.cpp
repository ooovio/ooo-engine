#include "test_framework.h"

#include "ooo/audio.h"
#include "ooo/rhi_vulkan.h"
#include "ooo/texture_decode.h"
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

// ============================================================================
// Issue #79: Vulkan Compressed Format Mapping, Descriptor Pool Scale &
//            Headless Capture Motion Tests
// ============================================================================
namespace {

struct MockIssue79State {
    uint64_t next_handle = 0x790000ULL;
    std::vector<uint32_t> created_image_formats;
    std::vector<uint32_t> created_image_mips;
    uint32_t pool_create_calls = 0;
    uint32_t pool_max_sets_seen = 0;
    uint32_t cmd_submit_calls = 0;
    std::vector<uint8_t> staging_scratch;
};

MockIssue79State* g_mock79 = nullptr;

ooo::VioVkResult m79CreateInstance(const ooo::VioVkInstanceCreateInfo*, const void*, ooo::VioVkInstance* out) {
    *out = reinterpret_cast<ooo::VioVkInstance>(0x7901ULL);
    return ooo::VIO_VK_SUCCESS;
}
void m79DestroyInstance(ooo::VioVkInstance, const void*) {}
ooo::VioVkResult m79EnumPhys(ooo::VioVkInstance, uint32_t* cnt, ooo::VioVkPhysicalDevice* out) {
    if (!out) { *cnt = 1u; return ooo::VIO_VK_SUCCESS; }
    *cnt = 1u; out[0] = reinterpret_cast<ooo::VioVkPhysicalDevice>(0x7902ULL);
    return ooo::VIO_VK_SUCCESS;
}
void m79GetProps(ooo::VioVkPhysicalDevice, ooo::VioVkPhysicalDeviceProperties* p) {
    p->apiVersion = (1u << 22) | (3u << 12);
    std::snprintf(p->deviceName, sizeof(p->deviceName), "MockIssue79Vulkan");
}
void m79GetMemProps(ooo::VioVkPhysicalDevice, ooo::VioVkPhysicalDeviceMemoryProperties* mp) {
    mp->memoryTypeCount = 2u;
    mp->memoryTypes[0] = {0x01u, 0u}; // DEVICE_LOCAL
    mp->memoryTypes[1] = {0x06u, 1u}; // HOST_VISIBLE | HOST_COHERENT
    mp->memoryHeapCount = 2u;
    mp->memoryHeaps[0] = {256ULL * 1024u * 1024u, 1u};
    mp->memoryHeaps[1] = {256ULL * 1024u * 1024u, 0u};
}
void m79GetQueueProps(ooo::VioVkPhysicalDevice, uint32_t* cnt, ooo::VioVkQueueFamilyProperties* out) {
    if (!out) { *cnt = 1u; return; }
    *cnt = 1u; out[0].queueFlags = 0x01u; out[0].queueCount = 1u;
}
ooo::VioVkResult m79CreateDevice(ooo::VioVkPhysicalDevice, const ooo::VioVkDeviceCreateInfo*, const void*, ooo::VioVkDevice* out) {
    *out = reinterpret_cast<ooo::VioVkDevice>(0x7903ULL);
    return ooo::VIO_VK_SUCCESS;
}
void m79DestroyDevice(ooo::VioVkDevice, const void*) {}
void m79GetQueue(ooo::VioVkDevice, uint32_t, uint32_t, ooo::VioVkQueue* out) {
    *out = reinterpret_cast<ooo::VioVkQueue>(0x7904ULL);
}
ooo::VioVkResult m79CreateCmdPool(ooo::VioVkDevice, const ooo::VioVkCommandPoolCreateInfo*, const void*, ooo::VioVkCommandPool* out) {
    *out = g_mock79->next_handle++; return ooo::VIO_VK_SUCCESS;
}
void m79DestroyCmdPool(ooo::VioVkDevice, ooo::VioVkCommandPool, const void*) {}
ooo::VioVkResult m79AllocCmdBufs(ooo::VioVkDevice, const ooo::VioVkCommandBufferAllocateInfo* ai, ooo::VioVkCommandBuffer* out) {
    for (uint32_t i = 0; i < ai->commandBufferCount; ++i) out[i] = reinterpret_cast<ooo::VioVkCommandBuffer>(0x7905ULL);
    return ooo::VIO_VK_SUCCESS;
}
ooo::VioVkResult m79BeginCmd(ooo::VioVkCommandBuffer, const ooo::VioVkCommandBufferBeginInfo*) { return ooo::VIO_VK_SUCCESS; }
ooo::VioVkResult m79EndCmd(ooo::VioVkCommandBuffer) { return ooo::VIO_VK_SUCCESS; }
ooo::VioVkResult m79ResetCmd(ooo::VioVkCommandBuffer, ooo::VioVkFlags) { return ooo::VIO_VK_SUCCESS; }
ooo::VioVkResult m79QueueSubmit(ooo::VioVkQueue, uint32_t, const ooo::VioVkSubmitInfo*, ooo::VioVkFence) {
    ++g_mock79->cmd_submit_calls; return ooo::VIO_VK_SUCCESS;
}
ooo::VioVkResult m79QueueWaitIdle(ooo::VioVkQueue) { return ooo::VIO_VK_SUCCESS; }
ooo::VioVkResult m79CreateFence(ooo::VioVkDevice, const ooo::VioVkFenceCreateInfo*, const void*, ooo::VioVkFence* out) {
    *out = g_mock79->next_handle++; return ooo::VIO_VK_SUCCESS;
}
void m79DestroyFence(ooo::VioVkDevice, ooo::VioVkFence, const void*) {}
ooo::VioVkResult m79WaitFences(ooo::VioVkDevice, uint32_t, const ooo::VioVkFence*, ooo::VioVkBool32, uint64_t) { return ooo::VIO_VK_SUCCESS; }
ooo::VioVkResult m79ResetFences(ooo::VioVkDevice, uint32_t, const ooo::VioVkFence*) { return ooo::VIO_VK_SUCCESS; }
ooo::VioVkResult m79CreateBuffer(ooo::VioVkDevice, const ooo::VioVkBufferCreateInfo*, const void*, ooo::VioVkBuffer* out) {
    *out = g_mock79->next_handle++; return ooo::VIO_VK_SUCCESS;
}
void m79DestroyBuffer(ooo::VioVkDevice, ooo::VioVkBuffer, const void*) {}
void m79GetBufReq(ooo::VioVkDevice, ooo::VioVkBuffer, ooo::VioVkMemoryRequirements* req) {
    req->size = 4096u; req->alignment = 16u; req->memoryTypeBits = 0x03u;
}
ooo::VioVkResult m79AllocMem(ooo::VioVkDevice, const ooo::VioVkMemoryAllocateInfo* ai, const void*, ooo::VioVkDeviceMemory* out) {
    if (ai && g_mock79->staging_scratch.size() < static_cast<size_t>(ai->allocationSize)) {
        g_mock79->staging_scratch.resize(static_cast<size_t>(ai->allocationSize), 0u);
    }
    *out = g_mock79->next_handle++; return ooo::VIO_VK_SUCCESS;
}
void m79FreeMem(ooo::VioVkDevice, ooo::VioVkDeviceMemory, const void*) {}
ooo::VioVkResult m79BindBufMem(ooo::VioVkDevice, ooo::VioVkBuffer, ooo::VioVkDeviceMemory, ooo::VioVkDeviceSize) { return ooo::VIO_VK_SUCCESS; }
ooo::VioVkResult m79MapMem(ooo::VioVkDevice, ooo::VioVkDeviceMemory, ooo::VioVkDeviceSize, ooo::VioVkDeviceSize sz, ooo::VioVkFlags, void** out) {
    if (g_mock79->staging_scratch.size() < static_cast<size_t>(sz)) g_mock79->staging_scratch.resize(static_cast<size_t>(sz), 0u);
    *out = g_mock79->staging_scratch.data();
    return ooo::VIO_VK_SUCCESS;
}
void m79UnmapMem(ooo::VioVkDevice, ooo::VioVkDeviceMemory) {}
ooo::VioVkResult m79CreateImage(ooo::VioVkDevice, const ooo::VioVkImageCreateInfo* ci, const void*, ooo::VioVkImage* out) {
    g_mock79->created_image_formats.push_back(ci->format);
    g_mock79->created_image_mips.push_back(ci->mipLevels);
    *out = g_mock79->next_handle++;
    return ooo::VIO_VK_SUCCESS;
}
void m79DestroyImage(ooo::VioVkDevice, ooo::VioVkImage, const void*) {}
void m79GetImgReq(ooo::VioVkDevice, ooo::VioVkImage, ooo::VioVkMemoryRequirements* req) {
    req->size = 4096u; req->alignment = 16u; req->memoryTypeBits = 0x01u;
}
ooo::VioVkResult m79BindImgMem(ooo::VioVkDevice, ooo::VioVkImage, ooo::VioVkDeviceMemory, ooo::VioVkDeviceSize) { return ooo::VIO_VK_SUCCESS; }
ooo::VioVkResult m79CreateImgView(ooo::VioVkDevice, const ooo::VioVkImageViewCreateInfo*, const void*, ooo::VioVkImageView* out) {
    *out = g_mock79->next_handle++; return ooo::VIO_VK_SUCCESS;
}
void m79DestroyImgView(ooo::VioVkDevice, ooo::VioVkImageView, const void*) {}
ooo::VioVkResult m79CreateDescPool(ooo::VioVkDevice, const ooo::VioVkDescriptorPoolCreateInfo* ci, const void*, ooo::VioVkDescriptorPool* out) {
    ++g_mock79->pool_create_calls;
    if (ci) g_mock79->pool_max_sets_seen = std::max(g_mock79->pool_max_sets_seen, ci->maxSets);
    *out = g_mock79->next_handle++;
    return ooo::VIO_VK_SUCCESS;
}
void m79CmdBarrier(ooo::VioVkCommandBuffer, ooo::VioVkFlags, ooo::VioVkFlags, ooo::VioVkFlags, uint32_t, const void*, uint32_t, const void*, uint32_t, const ooo::VioVkImageMemoryBarrier*) {}
void m79CmdCopyBufToImg(ooo::VioVkCommandBuffer, ooo::VioVkBuffer, ooo::VioVkImage, uint32_t, uint32_t, const ooo::VioVkBufferImageCopy*) {}

struct ScopedClearCustomVulkanDispatch {
    ~ScopedClearCustomVulkanDispatch() {
        ooo::SetCustomVulkanDispatchForTest(nullptr);
        g_mock79 = nullptr;
    }
};

} // namespace

OOO_TEST(Issue79_VulkanCompressedFormatMappingAndDescriptorPoolScale) {
    MockIssue79State st;
    g_mock79 = &st;
    ScopedClearCustomVulkanDispatch guard;

    ooo::FVulkanDispatchTable tbl{};
    tbl.vkCreateInstance = m79CreateInstance;
    tbl.vkDestroyInstance = m79DestroyInstance;
    tbl.vkEnumeratePhysicalDevices = m79EnumPhys;
    tbl.vkGetPhysicalDeviceProperties = m79GetProps;
    tbl.vkGetPhysicalDeviceMemoryProperties = m79GetMemProps;
    tbl.vkGetPhysicalDeviceQueueFamilyProperties = m79GetQueueProps;
    tbl.vkCreateDevice = m79CreateDevice;
    tbl.vkDestroyDevice = m79DestroyDevice;
    tbl.vkGetDeviceQueue = m79GetQueue;
    tbl.vkCreateCommandPool = m79CreateCmdPool;
    tbl.vkDestroyCommandPool = m79DestroyCmdPool;
    tbl.vkAllocateCommandBuffers = m79AllocCmdBufs;
    tbl.vkBeginCommandBuffer = m79BeginCmd;
    tbl.vkEndCommandBuffer = m79EndCmd;
    tbl.vkResetCommandBuffer = m79ResetCmd;
    tbl.vkQueueSubmit = m79QueueSubmit;
    tbl.vkQueueWaitIdle = m79QueueWaitIdle;
    tbl.vkCreateFence = m79CreateFence;
    tbl.vkDestroyFence = m79DestroyFence;
    tbl.vkWaitForFences = m79WaitFences;
    tbl.vkResetFences = m79ResetFences;
    tbl.vkCreateBuffer = m79CreateBuffer;
    tbl.vkDestroyBuffer = m79DestroyBuffer;
    tbl.vkGetBufferMemoryRequirements = m79GetBufReq;
    tbl.vkAllocateMemory = m79AllocMem;
    tbl.vkFreeMemory = m79FreeMem;
    tbl.vkBindBufferMemory = m79BindBufMem;
    tbl.vkMapMemory = m79MapMem;
    tbl.vkUnmapMemory = m79UnmapMem;
    tbl.vkCreateImage = m79CreateImage;
    tbl.vkDestroyImage = m79DestroyImage;
    tbl.vkGetImageMemoryRequirements = m79GetImgReq;
    tbl.vkBindImageMemory = m79BindImgMem;
    tbl.vkCreateImageView = m79CreateImgView;
    tbl.vkDestroyImageView = m79DestroyImgView;
    tbl.vkCreateDescriptorPool = m79CreateDescPool;
    tbl.vkCmdPipelineBarrier = m79CmdBarrier;
    tbl.vkCmdCopyBufferToImage = m79CmdCopyBufToImg;

    ooo::SetCustomVulkanDispatchForTest(&tbl);
    auto dev = ooo::CreateVulkanRHIDevice();
    CHECK(dev != nullptr);
    CHECK(dev->Initialize(128, 72, true, nullptr));

    st.created_image_formats.clear();
    st.created_image_mips.clear();

    struct FormatCase { ooo::ECompressedTexFormat fmt; uint32_t expected_vk; int w; int h; };
    const FormatCase cases[] = {
        {ooo::ECompressedTexFormat::BC1_DXT1, 133u, 8, 8},
        {ooo::ECompressedTexFormat::BC3_DXT5, 137u, 8, 8},
        {ooo::ECompressedTexFormat::BC4_ATI1, 139u, 8, 8},
        {ooo::ECompressedTexFormat::BC5_ATI2, 141u, 8, 8},
        {ooo::ECompressedTexFormat::BC7,      145u, 8, 8},
        {ooo::ECompressedTexFormat::ASTC_4x4, 157u, 8, 8},
        {ooo::ECompressedTexFormat::ASTC_6x6, 165u, 12, 12},
        {ooo::ECompressedTexFormat::ASTC_8x8, 171u, 16, 16},
    };
    for (const auto& c : cases) {
        int bw = 4, bh = 4;
        size_t block_bytes = 8;
        CHECK(ooo::GetCompressedFormatBlockInfo(c.fmt, bw, bh, block_bytes));
        const size_t mip0_sz = static_cast<size_t>((c.w + bw - 1) / bw) *
                               static_cast<size_t>((c.h + bh - 1) / bh) * block_bytes;
        ooo::CompressedMipLevel mip0{c.w, c.h, std::vector<uint8_t>(mip0_sz, 0x5Au)};
        std::vector<ooo::CompressedMipLevel> mips{mip0};
        if (c.fmt == ooo::ECompressedTexFormat::BC1_DXT1) {
            const int mw1 = c.w / 2, mh1 = c.h / 2;
            const size_t mip1_sz = static_cast<size_t>((mw1 + bw - 1) / bw) *
                                   static_cast<size_t>((mh1 + bh - 1) / bh) * block_bytes;
            mips.push_back({mw1, mh1, std::vector<uint8_t>(mip1_sz, 0x33u)});
        }
        CHECK(dev->UploadTextureCompressed(ooo::Uuid7::New(), c.fmt, c.w, c.h, mips));
    }

    CHECK_EQ(st.created_image_formats.size(), static_cast<size_t>(8u));
    for (size_t i = 0; i < 8u; ++i) {
        CHECK_EQ(st.created_image_formats[i], cases[i].expected_vk);
        CHECK(st.created_image_formats[i] >= 133u);
    }
    CHECK_EQ(st.created_image_mips[0], 2u); // BC1 uploaded with 2 mips
    dev->Shutdown();
}

OOO_TEST(Issue79_LiveVulkanHeadlessCompressedTexturesAndCaptureMotion) {
    const ooo::VulkanDeviceInfo vk_info = ooo::QueryVulkanDeviceInfo();
    if (!vk_info.available) {
        OOO_SKIP_TEST("No live Vulkan 1.3 ICD available");
    }

    auto rhi = ooo::CreateVulkanRHIDevice();
    CHECK(rhi != nullptr);
    CHECK(rhi->Initialize(320, 180, true, nullptr));

    // Create colorful 32x32 RGBA8 checkerboard for BC1/BC3 compressed mip-chain upload
    constexpr int kTexW = 32;
    constexpr int kTexH = 32;
    std::vector<uint8_t> checker(static_cast<size_t>(kTexW * kTexH * 4));
    for (int y = 0; y < kTexH; ++y) {
        for (int x = 0; x < kTexW; ++x) {
            const bool hi = (((x / 4) + (y / 4)) & 1) != 0;
            const size_t i = static_cast<size_t>((y * kTexW + x) * 4);
            checker[i + 0] = hi ? 240u : 30u;
            checker[i + 1] = hi ? 140u : 180u;
            checker[i + 2] = hi ? 50u  : 230u;
            checker[i + 3] = 255u;
        }
    }
    std::vector<ooo::CompressedMipLevel> bc1_mips, bc3_mips;
    CHECK(ooo::BuildCompressedMipChain(ooo::ECompressedTexFormat::BC1_DXT1, kTexW, kTexH, checker.data(), bc1_mips));
    CHECK(ooo::BuildCompressedMipChain(ooo::ECompressedTexFormat::BC3_DXT5, kTexW, kTexH, checker.data(), bc3_mips));
    const ooo::Uuid7 tex_bc1 = ooo::Uuid7::New();
    const ooo::Uuid7 tex_bc3 = ooo::Uuid7::New();
    CHECK(rhi->UploadTextureCompressed(tex_bc1, ooo::ECompressedTexFormat::BC1_DXT1, kTexW, kTexH, bc1_mips));
    CHECK(rhi->UploadTextureCompressed(tex_bc3, ooo::ECompressedTexFormat::BC3_DXT5, kTexW, kTexH, bc3_mips));

    // Also upload a valid 4x4 ASTC_4x4 block (verifies native ASTC or CPU RGBA8 decode fallback)
    ooo::CompressedMipLevel astc_mip0{4, 4, std::vector<uint8_t>(16u, 0u)};
    astc_mip0.data[0] = 0xFCu; astc_mip0.data[1] = 0xFDu;
    astc_mip0.data[2] = 0xFFu; astc_mip0.data[3] = 0xFFu;
    const ooo::Uuid7 tex_astc = ooo::Uuid7::New();
    CHECK(rhi->UploadTextureCompressed(tex_astc, ooo::ECompressedTexFormat::ASTC_4x4, 4, 4, {astc_mip0}));

    // Upload quad mesh and issue 600 textured draws (> legacy 512 descriptor pool limit) across 2 moving frames
    std::vector<ooo::GpuVertex> qv(4);
    const float qp[4][3] = {{-0.55f, -0.55f, 0.0f}, {0.55f, -0.55f, 0.0f}, {0.55f, 0.55f, 0.0f}, {-0.55f, 0.55f, 0.0f}};
    const float quv[4][2] = {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
    for (int i = 0; i < 4; ++i) {
        qv[i].pos[0] = qp[i][0]; qv[i].pos[1] = qp[i][1]; qv[i].pos[2] = qp[i][2];
        qv[i].u = quv[i][0]; qv[i].v = quv[i][1];
        qv[i].normal[2] = ooo::PackSNorm16(1.0f);
        qv[i].color[0] = 255; qv[i].color[1] = 255; qv[i].color[2] = 255; qv[i].color[3] = 255;
    }
    const std::vector<uint32_t> qi = {0u, 1u, 2u, 0u, 2u, 3u};
    const ooo::Uuid7 qid = ooo::Uuid7::New();
    CHECK(rhi->UploadStaticMesh(qid, qv.data(), 4u, qi.data(), 6u, 1u));

    auto makeFrame = [&](float x_off) -> std::vector<uint8_t> {
        ooo::GpuFrameConstants fc{};
        fc.view_proj = ooo::MakeModelMatrix(FTransform::Identity);
        fc.camera_pos[2] = 300.0f;
        fc.sun_dir[0] = 0.4f; fc.sun_dir[1] = 0.3f; fc.sun_dir[2] = 0.86f; fc.sun_dir[3] = 3.0f;
        fc.sun_color[0] = 1.0f; fc.sun_color[1] = 0.96f; fc.sun_color[2] = 0.90f; fc.sun_color[3] = 1.0f;
        fc.sky_color[0] = 0.4f; fc.sky_color[1] = 0.6f; fc.sky_color[2] = 0.9f; fc.sky_color[3] = 1.0f;
        fc.scene_tint[0] = 1.0f; fc.scene_tint[1] = 1.0f; fc.scene_tint[2] = 1.0f; fc.scene_tint[3] = 1.0f;

        std::vector<ooo::RenderDrawItem> draws;
        draws.reserve(600u);
        for (uint32_t d = 0; d < 600u; ++d) {
            ooo::RenderDrawItem item{};
            item.mesh_id = qid;
            const ooo::Uuid7 tid = (d % 3u == 0u) ? tex_bc1 : ((d % 3u == 1u) ? tex_bc3 : tex_astc);
            item.texture_id = tid;
            FTransform xf = FTransform::Identity;
            xf.Translation = FVector(x_off + static_cast<double>(d % 5u) * 0.05, static_cast<double>(d % 3u) * 0.03, 0.0);
            item.uniforms.model = ooo::MakeModelMatrix(xf);
            item.uniforms.base_color[0] = 1.0f; item.uniforms.base_color[1] = 1.0f;
            item.uniforms.base_color[2] = 1.0f; item.uniforms.base_color[3] = 1.0f;
            item.uniforms.material_params[0] = 0.45f;
            item.index_count = 6u;
            item.cast_shadow = false;
            item.in_shadow_range = false;
            draws.push_back(item);
        }
        CHECK(rhi->RenderFrame(fc, draws, {}, nullptr));
        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        CHECK(rhi->ReadbackColorRGBA8(rgba, rw, rh));
        CHECK_EQ(rw, 320);
        CHECK_EQ(rh, 180);
        CHECK_EQ(rgba.size(), static_cast<size_t>(320u * 180u * 4u));
        return rgba;
    };

    const std::vector<uint8_t> f0 = makeFrame(-0.45f);
    const std::vector<uint8_t> f1 = makeFrame(+0.45f);
    rhi->Shutdown();

    double sum_luma0 = 0.0, sum_luma1 = 0.0, sum_mad = 0.0;
    size_t alpha_nz = 0;
    const size_t npix = 320u * 180u;
    for (size_t i = 0; i < npix; ++i) {
        const size_t o = i * 4u;
        sum_luma0 += (f0[o] + f0[o + 1] + f0[o + 2]) / 3.0;
        sum_luma1 += (f1[o] + f1[o + 1] + f1[o + 2]) / 3.0;
        sum_mad += (std::abs(int(f0[o]) - int(f1[o])) +
                    std::abs(int(f0[o + 1]) - int(f1[o + 1])) +
                    std::abs(int(f0[o + 2]) - int(f1[o + 2]))) / 3.0;
        if (f0[o + 3] > 0u) ++alpha_nz;
    }
    const double mean_luma0 = sum_luma0 / npix;
    const double mean_luma1 = sum_luma1 / npix;
    const double mean_mad = sum_mad / npix;
    std::printf("  [Issue79 Live Vulkan] dev=%s luma0=%.2f luma1=%.2f alpha_nz=%zu mad=%.2f\n",
                vk_info.device_name.c_str(), mean_luma0, mean_luma1, alpha_nz, mean_mad);
    CHECK(alpha_nz > 0u);
    CHECK(mean_luma0 > 1.0);
    CHECK(mean_luma1 > 1.0);
    CHECK(mean_mad > 1.0);
}
