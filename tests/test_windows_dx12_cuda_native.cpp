#ifdef _WIN32

#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooo/audio.h"
#include "ooo/bvh.h"
#include "ooo/hot_reload.h"
#include "ooo/rhi.h"
#include "ooo/rhi_cuda.h"
#include "ooo/rhi_dx12.h"
#include "ooo/rhi_vulkan.h"
#include "ooo/vio_gpu_scene.h"
#include "ooo/vio_media.h"
#include "ooo/vio_meshlet.h"
#include "ooo/vio_pcg.h"
#include "ooo/vio_script_x64_jit.h"
#include "ooo/vio_sdf_gi.h"
#include "ooo/vio_vsm.h"
#include "ooo/window.h"

#include "ue/Engine/World.h"
#include "ue/GameFramework/PlayerController.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <thread>
#include <vector>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#ifndef WM_INPUT_DEVICE_CHANGE
#define WM_INPUT_DEVICE_CHANGE 0x00FE
#endif
#ifndef GIDC_ARRIVAL
#define GIDC_ARRIVAL 1
#endif
#ifndef GIDC_REMOVAL
#define GIDC_REMOVAL 2
#endif

namespace fs = std::filesystem;

namespace {

using namespace ooo;

static GpuMat4 WinMakeIdentity() {
    GpuMat4 m{};
    m.m[0] = m.m[5] = m.m[10] = m.m[15] = 1.0f;
    return m;
}

static GpuMat4 WinMakeTranslate(float x, float y, float z) {
    GpuMat4 m = WinMakeIdentity();
    m.m[12] = x; m.m[13] = y; m.m[14] = z;
    return m;
}

static void WinMakeCube(float half, uint8_t r, uint8_t g, uint8_t b,
                        std::vector<GpuVertex>& out_v, std::vector<uint32_t>& out_i) {
    out_v.clear(); out_i.clear();
    struct Face { float n[3]; float p[4][3]; };
    const Face faces[6] = {
        {{ 0, 0, 1}, {{-half,-half, half},{ half,-half, half},{ half, half, half},{-half, half, half}}},
        {{ 0, 0,-1}, {{-half, half,-half},{ half, half,-half},{ half,-half,-half},{-half,-half,-half}}},
        {{ 1, 0, 0}, {{ half,-half,-half},{ half, half,-half},{ half, half, half},{ half,-half, half}}},
        {{-1, 0, 0}, {{-half, half,-half},{-half,-half,-half},{-half,-half, half},{-half, half, half}}},
        {{ 0, 1, 0}, {{-half, half,-half},{ half, half,-half},{ half, half, half},{-half, half, half}}},
        {{ 0,-1, 0}, {{-half,-half, half},{ half,-half, half},{ half,-half,-half},{-half,-half,-half}}}
    };
    const float uvs[4][2] = {{0,0},{1,0},{1,1},{0,1}};
    for (int f = 0; f < 6; ++f) {
        uint32_t base = static_cast<uint32_t>(out_v.size());
        for (int k = 0; k < 4; ++k) {
            GpuVertex v{};
            v.pos[0] = faces[f].p[k][0];
            v.pos[1] = faces[f].p[k][1];
            v.pos[2] = faces[f].p[k][2];
            v.u = uvs[k][0];
            v.v = uvs[k][1];
            v.normal[0] = static_cast<int16_t>(faces[f].n[0] * 32767.f);
            v.normal[1] = static_cast<int16_t>(faces[f].n[1] * 32767.f);
            v.normal[2] = static_cast<int16_t>(faces[f].n[2] * 32767.f);
            v.color[0] = r; v.color[1] = g; v.color[2] = b; v.color[3] = 255;
            out_v.push_back(v);
        }
        out_i.push_back(base + 0); out_i.push_back(base + 1); out_i.push_back(base + 2);
        out_i.push_back(base + 0); out_i.push_back(base + 2); out_i.push_back(base + 3);
    }
}

} // namespace

// ============================================================================
// 1. DirectX 12 SM 6.5 Hardware Adapter, Capabilities, AAA Pipeline & Readbacks
// ============================================================================
OOO_TEST(WindowsNative_Dx12CapabilitiesAndAAAFeatures) {
    DX12DeviceInfo info = QueryDX12DeviceInfo();
    const bool hw_gpu = info.available;
    if (!hw_gpu) {
        if (ooo_test::RequireLiveGpu()) {
            CHECK(false);
            return;
        }
        std::printf("  [WARP] WindowsNative_Dx12CapabilitiesAndAAAFeatures: running on D3D12 WARP software adapter\n");
    } else {
        CHECK(info.adapter_count >= 1);
        CHECK(info.adapter_name.find("Basic Render Driver") == std::string::npos);
        CHECK(info.adapter_name.find("WARP") == std::string::npos);
        CHECK(info.dedicated_video_mem >= 1024ull * 1024ull * 1024ull);
    }

    const std::string cache_dir = ooo_test::TempFilePath("ooo_win_native_dxil_cache");
    std::error_code ec;
    fs::remove_all(cache_dir, ec);

    auto dev = CreateDX12RHIDevice();
    CHECK(dev != nullptr);
    dev->SetShaderCachePath(cache_dir);
    CHECK(dev->Initialize(1280, 720, true, nullptr));

    if (hw_gpu) {
        CHECK(dev->SupportsHardwareRayTracing());
        CHECK(dev->SupportsMeshShaders());
    }
    CHECK(dev->SupportsVisibilityBuffer());
    CHECK(dev->SupportsGpuClothAndHair());
    CHECK(dev->SupportsIndirectDraw());

    // Upload cube mesh + DXR 1.1 BLAS build/refit/TLAS
    std::vector<GpuVertex> cv;
    std::vector<uint32_t> ci;
    WinMakeCube(60.0f, 240, 140, 48, cv, ci);
    Uuid7 cube_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(cube_id, cv.data(), static_cast<uint32_t>(cv.size()),
                                ci.data(), static_cast<uint32_t>(ci.size()), 1u));
    if (dev->SupportsHardwareRayTracing()) {
        CHECK(dev->BuildRayTracingBLAS(cube_id));
        CHECK(dev->RefitRayTracingBLAS(cube_id));
        RtInstanceDesc inst{};
        inst.mesh_id = cube_id;
        inst.transform = WinMakeTranslate(0.0f, 0.0f, 60.0f);
        inst.albedo[0] = 0.9f; inst.albedo[1] = 0.55f; inst.albedo[2] = 0.18f;
        inst.roughness = 0.25f;
        CHECK(dev->BuildRayTracingTLAS({inst}));
        CHECK(dev->HasRayTracingTLAS());
    }

    // Upload BC1 and BC7 block-compressed textures (4x4 = 1 block each)
    {
        CompressedMipLevel m1{4, 4, std::vector<uint8_t>(8u, 0xFFu)};
        CHECK(dev->UploadTextureCompressed(Uuid7::New(), ECompressedTexFormat::BC1_DXT1, 4, 4, {m1}));
        CompressedMipLevel m7{4, 4, std::vector<uint8_t>(16u, 0x80u)};
        CHECK(dev->UploadTextureCompressed(Uuid7::New(), ECompressedTexFormat::BC7, 4, 4, {m7}));
    }

    // Sparse Brick SDF GI + Radiance Cache upload
    {
        FVioSparseSdfBrickGrid sdf;
        FVioRadianceCache rc;
        CHECK(dev->UploadSparseSdfAndRadianceCache(sdf, rc));
    }

    // Ocean Wave & Stockham 2D FFT compute
    {
        GpuOceanComputeParams op{};
        op.grid_size = 32u;
        op.patch_size_cm = 3000.0f;
        op.wind_speed_mps = 14.0f;
        op.time_s = 1.5f;
        op.wind_dir[0] = 0.8f; op.wind_dir[1] = 0.6f;
        op.choppiness = 1.1f;
        op.foam_threshold = 0.1f;
        std::vector<float> wave_out;
        CHECK(dev->StepOceanWaveComputeGpu(op, wave_out));
        CHECK_EQ(wave_out.size(), 32u * 32u * 4u);

        GpuOceanFftParams fp{};
        fp.grid_size = 32u;
        fp.patch_size_cm = 3000.0f;
        fp.wind_speed_mps = 14.0f;
        fp.time_s = 1.5f;
        fp.wind_dir[0] = 0.8f; fp.wind_dir[1] = 0.6f;
        fp.choppiness = 1.2f;
        fp.foam_threshold = 0.08f;
        std::vector<float> fft_out;
        CHECK(dev->StepOceanFftGpu(fp, fft_out));
        CHECK_EQ(fft_out.size(), 32u * 32u * 4u);
    }

    // GPU XPBD Cloth & Groom Hair stepping
    {
        std::vector<GpuClothParticle> cloth(4);
        for (int i = 0; i < 4; ++i) {
            cloth[i].pos_invmass[0] = static_cast<float>(i) * 10.f;
            cloth[i].pos_invmass[2] = 100.f;
            cloth[i].pos_invmass[3] = (i == 0) ? 0.0f : 1.0f;
            cloth[i].prev_pos_pad[0] = cloth[i].pos_invmass[0];
            cloth[i].prev_pos_pad[1] = cloth[i].pos_invmass[1];
            cloth[i].prev_pos_pad[2] = cloth[i].pos_invmass[2];
        }
        GpuClothConstraint cc{}; cc.i0 = 0; cc.i1 = 1; cc.rest_len = 10.f; cc.compliance = 0.001f;
        GpuClothStepParams cp{};
        cp.counts[0] = 4u; cp.counts[1] = 1u; cp.counts[2] = 4u; cp.counts[3] = 1u;
        cp.gravity_dt[2] = -980.0f; cp.gravity_dt[3] = 1.0f / 60.0f;
        CHECK(dev->StepClothXpbdGpu(cp, {cc}, cloth));
        CHECK(cloth[1].pos_invmass[2] < 100.0f);

        std::vector<GpuHairPoint> rest(4), pts(4);
        for (int i = 0; i < 4; ++i) {
            rest[i].pos_invmass[2] = 150.f - static_cast<float>(i) * 8.f;
            rest[i].pos_invmass[3] = (i == 0) ? 0.0f : 1.0f;
            rest[i].prev_pos_restlen[0] = rest[i].pos_invmass[0];
            rest[i].prev_pos_restlen[1] = rest[i].pos_invmass[1];
            rest[i].prev_pos_restlen[2] = rest[i].pos_invmass[2];
            rest[i].prev_pos_restlen[3] = 8.0f;
            pts[i] = rest[i];
        }
        GpuHairStepParams hp{};
        hp.counts[0] = 1u; hp.counts[1] = 4u; hp.counts[2] = 4u; hp.counts[3] = 0u;
        hp.gravity_dt[2] = -980.0f; hp.gravity_dt[3] = 1.0f / 60.0f;
        hp.wind_stiff[0] = 200.0f; hp.wind_stiff[3] = 0.5f;
        CHECK(dev->StepGroomHairGpu(hp, rest, pts));
        CHECK(std::isfinite(pts[3].pos_invmass[0]));
    }

    // GPU Particle Sim parity vs CPU reference
    {
        GpuParticleSimParams sp{};
        sp.gravity_dt[2] = -980.0f; sp.gravity_dt[3] = 1.0f / 60.0f;
        sp.drag_curl[0] = 0.4f; sp.drag_curl[1] = 60.0f; sp.drag_curl[2] = 0.02f; sp.drag_curl[3] = 1.0f;
        sp.start_color[0] = 1.f; sp.start_color[1] = 0.7f; sp.start_color[2] = 0.2f; sp.start_color[3] = 1.f;
        sp.end_color[0] = 0.8f; sp.end_color[1] = 0.1f; sp.end_color[2] = 0.05f; sp.end_color[3] = 0.f;
        sp.count = 64u;
        std::vector<GpuParticleState> cpu_p(sp.count);
        for (uint32_t i = 0; i < sp.count; ++i) {
            cpu_p[i].pos_age[0] = static_cast<float>(i) * 2.0f;
            cpu_p[i].pos_age[2] = 40.0f;
            cpu_p[i].vel_life[2] = 200.0f;
            cpu_p[i].vel_life[3] = 2.0f;
            cpu_p[i].size_flags[0] = 12.f; cpu_p[i].size_flags[1] = 12.f; cpu_p[i].size_flags[2] = 4.f;
        }
        auto gpu_p = cpu_p;
        CpuReferenceParticleSim(sp, cpu_p);
        CHECK(dev->SimulateGpuParticles(sp, gpu_p));
        for (uint32_t i = 0; i < sp.count; ++i) {
            CHECK_NEAR(gpu_p[i].pos_age[0], cpu_p[i].pos_age[0], 1e-2f);
            CHECK_NEAR(gpu_p[i].pos_age[2], cpu_p[i].pos_age[2], 1e-2f);
        }
    }

    // Clustered Lights
    {
        GpuClusteredLight lt{};
        lt.pos_radius[0] = 100.f; lt.pos_radius[2] = 160.f; lt.pos_radius[3] = 600.f;
        lt.color_inten[0] = 1.f; lt.color_inten[1] = 0.85f; lt.color_inten[2] = 0.6f; lt.color_inten[3] = 3.0f;
        CHECK(dev->UploadClusteredLights({lt}));
    }

    // Render 1280x720 frame with VisBuf enabled, check timestamps + readbacks + PNG capture
    dev->SetVisibilityBufferEnabled(true);
    CHECK(dev->IsVisibilityBufferEnabled());

    GpuFrameConstants fc{};
    const FVector eye(-240.0, -210.0, 145.0);
    const FVector tgt(0.0, 0.0, 60.0);
    fc.view_proj = MultiplyMat4(MakePerspectiveMatrixZUp(55.0f, 16.0f / 9.0f, 5.0f, 50000.0f),
                                MakeViewMatrixZUp(eye, (tgt - eye).Rotation()));
    fc.prev_view_proj = MultiplyMat4(MakePerspectiveMatrixZUp(55.0f, 16.0f / 9.0f, 5.0f, 50000.0f),
                                     MakeViewMatrixZUp(eye + FVector(4.0, 0.0, 0.0), (tgt - eye).Rotation()));
    fc.inv_view_proj = InvertMat4(fc.view_proj);
    fc.camera_pos[0] = static_cast<float>(eye.X);
    fc.camera_pos[1] = static_cast<float>(eye.Y);
    fc.camera_pos[2] = static_cast<float>(eye.Z);
    fc.sun_dir[0] = 0.5f; fc.sun_dir[1] = 0.3f; fc.sun_dir[2] = 0.8f; fc.sun_dir[3] = 3.0f;
    fc.sun_color[0] = 1.0f; fc.sun_color[1] = 0.95f; fc.sun_color[2] = 0.88f; fc.sun_color[3] = 1.0f;
    fc.sky_color[0] = 0.45f; fc.sky_color[1] = 0.68f; fc.sky_color[2] = 0.95f;
    fc.scene_tint[0] = fc.scene_tint[1] = fc.scene_tint[2] = fc.scene_tint[3] = 1.0f;

    RenderDrawItem d{};
    d.mesh_id = cube_id;
    d.index_count = static_cast<uint32_t>(ci.size());
    d.actor_pick_id = 42u;
    d.uniforms.model = WinMakeTranslate(0.0f, 0.0f, 60.0f);
    d.uniforms.base_color[0] = 0.95f; d.uniforms.base_color[1] = 0.55f; d.uniforms.base_color[2] = 0.15f; d.uniforms.base_color[3] = 1.0f;
    d.uniforms.material_params[0] = 0.25f; d.uniforms.material_params[1] = 0.6f;

    CHECK(dev->RenderFrameAAA(fc, {}, {d}, {}, {}, nullptr));
    CHECK(dev->LastFrameGpuMs() >= 0.0);

    std::vector<float> vel; int vw = 0, vh = 0;
    CHECK(dev->ReadbackVelocityBufferRG16F(vel, vw, vh));
    CHECK_EQ(vw, 1280); CHECK_EQ(vh, 720);

    std::vector<uint32_t> pick; int pw = 0, ph = 0;
    CHECK(dev->ReadbackActorPickIds(pick, pw, ph));
    CHECK_EQ(pw, 1280); CHECK_EQ(ph, 720);

    std::vector<uint8_t> sheet; int sw = 0, sh = 0;
    CHECK(dev->ReadbackGBufferContactSheetRGBA8(sheet, sw, sh));
    CHECK_EQ(sw, 1280); CHECK_EQ(sh, 720);
    CHECK_EQ(sheet.size(), static_cast<size_t>(1280u * 720u * 4u));

    const std::string png_out = ooo_test::ArtifactDir() + "/win_native_dx12_1280x720.png";
    CHECK(dev->SaveLastFramePNG(png_out));
    CHECK(fs::is_regular_file(png_out, ec) && fs::file_size(png_out) > 8000u);

    CHECK(dev->ReloadShaders());
    dev->Shutdown();

    // DXIL disk cache hit across device re-init
    auto dev2 = CreateDX12RHIDevice();
    CHECK(dev2 != nullptr);
    dev2->SetShaderCachePath(cache_dir);
    CHECK(dev2->Initialize(320, 180, true, nullptr));
    CHECK(dev2->WasLastShaderCacheHit());
    dev2->Shutdown();
    fs::remove_all(cache_dir, ec);
}

// ============================================================================
// 2. Real NVIDIA CUDA 13.5 Kernel Parity (sm_89) & Zero-Copy DX12<->CUDA Interop
// ============================================================================
#ifdef OOO_ENABLE_CUDA
OOO_TEST(WindowsNative_CudaRealKernelsAndInterop) {
    CudaDeviceInfo cinfo = QueryCudaDeviceInfo();
    CHECK(cinfo.available);
    CHECK(cinfo.device_count >= 1);
    CHECK(cinfo.compute_major >= 8);
    CHECK(cinfo.total_global_mem >= 8ull * 1024ull * 1024ull * 1024ull);

    // 1. Particle sim GPU parity vs CPU ref
    {
        GpuParticleSimParams sp{};
        sp.gravity_dt[2] = -980.0f; sp.gravity_dt[3] = 1.0f / 60.0f;
        sp.drag_curl[0] = 0.3f; sp.drag_curl[1] = 45.0f; sp.drag_curl[2] = 0.02f; sp.drag_curl[3] = 1.0f;
        sp.start_color[0] = 1.0f; sp.start_color[1] = 0.6f; sp.start_color[2] = 0.2f; sp.start_color[3] = 1.0f;
        sp.end_color[0] = 0.2f; sp.end_color[1] = 0.1f; sp.end_color[2] = 0.05f; sp.end_color[3] = 0.0f;
        sp.count = 256u;
        std::vector<GpuParticleState> cpu_p(sp.count);
        for (uint32_t i = 0; i < sp.count; ++i) {
            cpu_p[i].pos_age[0] = static_cast<float>(i) * 1.5f;
            cpu_p[i].pos_age[1] = static_cast<float>(i % 13) * 3.0f;
            cpu_p[i].pos_age[2] = 30.0f;
            cpu_p[i].vel_life[2] = 180.0f;
            cpu_p[i].vel_life[3] = 2.0f;
            cpu_p[i].size_flags[0] = 10.f; cpu_p[i].size_flags[1] = 10.f; cpu_p[i].size_flags[2] = 2.f;
        }
        auto gpu_p = cpu_p;
        CpuReferenceParticleSim(sp, cpu_p);
        CHECK(CudaSimulateParticles(sp, gpu_p));
        for (uint32_t i = 0; i < sp.count; ++i) {
            CHECK_NEAR(gpu_p[i].pos_age[0], cpu_p[i].pos_age[0], 1e-3f);
            CHECK_NEAR(gpu_p[i].pos_age[2], cpu_p[i].pos_age[2], 1e-3f);
        }
    }

    // 2. CUDA Graph capture helper
    {
        float max_err = 999.0f;
        CHECK(CudaVerifyGraphCapture(256u, &max_err));
        CHECK(max_err < 1e-3f);
    }

    // 3. SVGF A-Trous denoise GPU parity
    {
        const int sw = 32, sh = 32;
        std::vector<float> noisy(sw * sh * 4, 0.0f), normals(sw * sh * 4, 0.0f), depth(sw * sh, 0.5f);
        for (int y = 0; y < sh; ++y) {
            for (int x = 0; x < sw; ++x) {
                size_t idx = static_cast<size_t>(y * sw + x);
                float c = ((x + y) & 1) ? 0.9f : 0.1f;
                noisy[idx * 4 + 0] = c; noisy[idx * 4 + 1] = c; noisy[idx * 4 + 2] = c; noisy[idx * 4 + 3] = 0.25f;
                normals[idx * 4 + 0] = 0.5f; normals[idx * 4 + 1] = 0.5f; normals[idx * 4 + 2] = 1.0f; normals[idx * 4 + 3] = 0.5f;
            }
        }
        std::vector<float> ref_d, gpu_d;
        CpuReferenceSvgfAtrousDenoise(noisy.data(), normals.data(), depth.data(), sw, sh, 1, 32.0f, 1.0f, 4.0f, ref_d);
        CHECK(CudaSvgfAtrousDenoise(noisy.data(), normals.data(), depth.data(), sw, sh, 1, 32.0f, 1.0f, 4.0f, gpu_d));
        CHECK_EQ(gpu_d.size(), ref_d.size());
        for (size_t i = 0; i < ref_d.size(); ++i) {
            CHECK_NEAR(gpu_d[i], ref_d[i], 1e-4f);
        }
    }

    // 4. VSM Page Marking GPU parity
    {
        FVioVirtualShadowMap vsm;
        vsm.UpdateClipmaps(FVector(0, 0, 200), FVector(0.3, 0.4, 0.85).GetSafeNormal());
        GpuMat4 vp = MultiplyMat4(MakePerspectiveMatrixZUp(75.0f, 16.0f / 9.0f, 2.0f, 50000.0f),
                                  MakeViewMatrixZUp(FVector(0, 0, 200), FRotator(-20, 0, 0)));
        GpuMat4 ivp = InvertMat4(vp);
        float cam[3] = {0.f, 0.f, 200.f};
        GpuMat4 clip_vps[4]; float clip_dists[4];
        for (uint32_t lv = 0; lv < 4; ++lv) {
            clip_vps[lv] = vsm.GetClipmap(lv).view_proj;
            clip_dists[lv] = vsm.GetClipmap(lv).half_extent_cm;
        }
        std::vector<float> depth(64u * 36u, 0.5f);
        std::vector<uint32_t> ref_req, gpu_req;
        CpuReferenceVsmMarkPages(depth.data(), 64, 36, ivp, cam, clip_vps, clip_dists, ref_req);
        CHECK(CudaVsmMarkPages(depth.data(), 64, 36, ivp, cam, clip_vps, clip_dists, gpu_req));
        CHECK_EQ(gpu_req.size(), ref_req.size());
        CHECK(gpu_req == ref_req);
    }

    // 5. Surface-cache probe bake GPU parity
    {
        std::vector<FVioSHIrradiance> probes(8);
        for (size_t i = 0; i < probes.size(); ++i) {
            for (int b = 0; b < 4; ++b) {
                probes[i].sh[b][0] = static_cast<float>(i + b) * 0.1f;
                probes[i].sh[b][1] = static_cast<float>(i) * 0.2f;
                probes[i].sh[b][2] = 0.5f;
                probes[i].sh[b][3] = 0.9f;
            }
        }
        std::vector<float> r0, r1, r2, r3, g0, g1, g2, g3;
        CpuReferenceBakeSurfaceCacheProbes(probes, r0, r1, r2, r3);
        CHECK(CudaBakeSurfaceCacheProbes(probes, g0, g1, g2, g3));
        for (size_t i = 0; i < r0.size(); ++i) {
            CHECK_NEAR(g0[i], r0[i], 1e-4f);
            CHECK_NEAR(g1[i], r1[i], 1e-4f);
            CHECK_NEAR(g2[i], r2[i], 1e-4f);
            CHECK_NEAR(g3[i], r3[i], 1e-4f);
        }
    }

    // 6. Dynamic BVH Refit GPU parity
    {
        std::vector<BVHTriangle> tris(2);
        tris[0].v0[0] = 0; tris[0].v0[1] = 0; tris[0].v0[2] = 0;
        tris[0].v1[0] = 10; tris[0].v1[1] = 0; tris[0].v1[2] = 0;
        tris[0].v2[0] = 0; tris[0].v2[1] = 10; tris[0].v2[2] = 5;
        tris[1].v0[0] = 20; tris[1].v0[1] = 0; tris[1].v0[2] = 0;
        tris[1].v1[0] = 30; tris[1].v1[1] = 5; tris[1].v1[2] = 0;
        tris[1].v2[0] = 20; tris[1].v2[1] = 10; tris[1].v2[2] = 8;
        std::vector<uint32_t> tidx = {0, 1};
        std::vector<BVHNode> nodes(3);
        nodes[0].left_or_first = 1; nodes[0].count = 0;
        nodes[1].left_or_first = 0; nodes[1].count = 1;
        nodes[2].left_or_first = 1; nodes[2].count = 1;
        auto ref_n = nodes;
        CpuReferenceRefitBvh(ref_n, tris, tidx);
        CHECK(CudaRefitBvh(nodes, tris, tidx));
        for (size_t i = 0; i < nodes.size(); ++i) {
            for (int a = 0; a < 3; ++a) {
                CHECK_NEAR(nodes[i].bmin[a], ref_n[i].bmin[a], 1e-4f);
                CHECK_NEAR(nodes[i].bmax[a], ref_n[i].bmax[a], 1e-4f);
            }
        }
    }

    // 7. XPBD Cloth GPU prediction + solve parity
    {
        std::vector<float> pos = {0,0,100,0, 10,0,100,1, 20,0,100,1};
        std::vector<float> vel(9, 0.0f);
        std::vector<FVioCudaClothConstraint> cs = {{0, 1, 10.f, 0.001f}, {1, 2, 10.f, 0.001f}};
        const float grav[3] = {0.f, 0.f, -980.f};
        const float wind[3] = {50.f, 0.f, 0.f};
        auto ref_pos = pos; auto ref_vel = vel;
        CpuReferenceStepXpbdCloth(ref_pos, ref_vel, cs, grav, wind, 1.0f / 60.0f, 4);
        CHECK(CudaStepXpbdCloth(pos, vel, cs, grav, wind, 1.0f / 60.0f, 4));
        for (size_t i = 0; i < pos.size(); ++i) CHECK_NEAR(pos[i], ref_pos[i], 1e-4f);
        for (size_t i = 0; i < vel.size(); ++i) CHECK_NEAR(vel[i], ref_vel[i], 1e-3f);
    }

    // 8. Zero-copy DX12 <-> CUDA External Memory & D3D12Fence Timeline Semaphore Interop
    {
        float interop_err = 999.0f;
        CHECK(VerifyDX12CudaExternalInterop(256u, &interop_err));
        CHECK(interop_err < 1e-4f);
    }
}
#endif

// ============================================================================
// 3. Windows Native Subsystems: WASAPI, Media Foundation, Win32, Watcher, x64 JIT
// ============================================================================
OOO_TEST(WindowsNative_AudioMediaWindowWatcherJit) {
    // 1. WASAPI backend query + safe start/stop
    auto backends = AudioEngine::QueryAvailableBackends();
    bool found_wasapi = false;
    for (const auto& b : backends) {
        if (b.backend == EVioAudioBackend::WASAPI) found_wasapi = true;
    }
    CHECK(found_wasapi);
    auto& ae = AudioEngine::Get();
    (void)ae.SelectBackend(EVioAudioBackend::WASAPI);
    (void)ae.StartOutputDevice();
    ae.StopOutputDevice();
    CHECK(ae.SelectBackend(EVioAudioBackend::Null));

    // 2. Media Foundation H.264 MP4 encode + decode round-trip
    {
        const int VW = 160, VH = 96;
        std::vector<FVioVideoFrame> src(6);
        for (int f = 0; f < 6; ++f) {
            src[f].Width = VW; src[f].Height = VH;
            src[f].RGBA8.resize(static_cast<size_t>(VW * VH * 4), 255u);
            for (int y = 0; y < VH; ++y) {
                for (int x = 0; x < VW; ++x) {
                    size_t o = static_cast<size_t>((y * VW + x) * 4);
                    src[f].RGBA8[o + 0] = static_cast<uint8_t>((f < 3) ? 220 : 40);
                    src[f].RGBA8[o + 1] = static_cast<uint8_t>(60);
                    src[f].RGBA8[o + 2] = static_cast<uint8_t>((f < 3) ? 40 : 220);
                    src[f].RGBA8[o + 3] = 255u;
                }
            }
        }
        const std::string mp4 = ooo_test::TempFilePath("ooo_win_mf_roundtrip.mp4");
        std::error_code ec;
        fs::remove(mp4, ec);
        if (EncodeTestMp4VideoHardware(mp4, src, 30.0f)) {
            CHECK(fs::is_regular_file(mp4, ec) && fs::file_size(mp4) > 512u);
            std::vector<FVioVideoFrame> dec;
            float fps = 0.0f;
            CHECK(DecodeVideoFileHardware(mp4, dec, fps, 16));
            CHECK(dec.size() >= 3u);
            CHECK_EQ(dec[0].Width, VW);
            CHECK_EQ(dec[0].Height, VH);
        } else if (ooo_test::RequireLiveGpu()) {
            CHECK(false);
        } else {
            std::printf("  [SKIP] Media Foundation H.264 MFT unavailable on host\n");
        }
        fs::remove(mp4, ec);
    }

    // 3. Win32 PlatformWindow + XInput gamepad mapping
    {
        PlatformWindow win;
        CHECK(win.Create("ooo-win-test", 320, 180, true));
        UWorld* w = NewObject<UWorld>(nullptr, TEXT("WinInputWorld"));
        APlayerController* pc = w->SpawnActor<APlayerController>();
        GamepadInputState gs{};
        gs.left_x = 0.75f; gs.left_y = 0.85f; gs.face_bottom = true;
        GamepadPrevState prev{};
        ApplyGamepadStateToPlayerController(pc, gs, prev, 0.15f);
        CHECK(prev.move_fwd && prev.move_right && prev.face_bottom);
        win.PumpEvents(pc);
        win.Destroy();
    }

    // 4. Windows kernel directory watcher
    {
        const std::string fpath = ooo_test::TempFilePath("ooo_win_watcher_test.hlsl");
        { std::ofstream f(fpath, std::ios::trunc); f << "// v1\n"; }
        FVioHotReloader hr;
        CHECK(hr.WatchFile(fpath));
        CHECK(hr.EnableKernelWatcher(true));
        CHECK(hr.IsKernelWatcherActive());
        std::thread writer([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            std::ofstream f(fpath, std::ios::trunc);
            f << "// v2 modified\n";
            f.flush();
        });
        auto ev = hr.WaitForEvents(2000, nullptr);
        writer.join();
        CHECK(ev.events.size() == 1u);
        hr.Clear();
        std::error_code ec;
        fs::remove(fpath, ec);
    }

    // 5. x86-64 SSE4.1 JIT Compiler + Hot-Swap Cache
    {
        CHECK(FVioX64JitCompiler::IsSupportedOnHost());
        FVioRegProgram p;
        p.num_regs = 6;
        p.instrs = {
            {EVioRegOp::LoadInt,   1, 0, 0, 0, 0.0, 0},
            {EVioRegOp::LoadInt,   2, 0, 0, 1, 0.0, 0},
            {EVioRegOp::LoadInt,   3, 0, 0, 1, 0.0, 0},
            {EVioRegOp::Less,      4, 0, 2, 0, 0.0, 0},
            {EVioRegOp::Not,       5, 4, 0, 0, 0.0, 0},
            {EVioRegOp::JumpIfNot, 0, 5, 0, 0, 0.0, 9},
            {EVioRegOp::Add,       1, 1, 2, 0, 0.0, 0},
            {EVioRegOp::Add,       2, 2, 3, 0, 0.0, 0},
            {EVioRegOp::Jump,      0, 0, 0, 0, 0.0, 3},
            {EVioRegOp::Return,    0, 1, 0, 0, 0.0, 0}
        };
        std::string err;
        auto blk = FVioX64JitCompiler::CompileForMode(p, false, &err);
        CHECK(blk != nullptr);
        int64_t regs[6] = {100, 0, 0, 0, 0, 0}, res = 0, st = -1;
        CHECK(FVioX64JitCompiler::ExecuteInt64(*blk, regs, 6, 100000, res, st));
        CHECK_EQ(st, FVioX64JitCompiler::kStatusOk);
        CHECK_EQ(res, 5050LL);

        int64_t regs_to[6] = {100, 0, 0, 0, 0, 0};
        CHECK(!FVioX64JitCompiler::ExecuteInt64(*blk, regs_to, 6, 10, res, st));
        CHECK_EQ(st, FVioX64JitCompiler::kStatusTimeout);

        double jit_ms = 0.0, scalar_ms = 0.0, compile_ms = 0.0;
        CHECK(UVioPCGGraph::BenchmarkJitVsScalar(16384u, jit_ms, scalar_ms, compile_ms));
        CHECK(compile_ms < 10.0);
        CHECK(jit_ms < scalar_ms);

        FVioX64JitHotCache cache;
        Uuid7 sid = Uuid7::New();
        double cms = 0.0; bool swapped = false;
        auto b1 = cache.CompileOrGet(sid, 1ULL, p, &cms, &swapped);
        CHECK(b1 != nullptr && !swapped);
        auto b2 = cache.CompileOrGet(sid, 2ULL, p, &cms, &swapped);
        CHECK(b2 != nullptr && swapped && cache.HotSwapCount() == 1u);
    }
}

OOO_TEST(WindowsNative_Dx12VisBufSm66BindlessAndPersistentPerf) {
    DX12DeviceInfo info = QueryDX12DeviceInfo();
    if (!info.available) {
        OOO_SKIP_TEST("WindowsNative_Dx12VisBufSm66BindlessAndPersistentPerf: no live hardware DX12 GPU");
    }

    auto dev = CreateDX12RHIDevice();
    CHECK(dev != nullptr);
    CHECK(dev->Initialize(1280, 720, true, nullptr));
    CHECK(dev->SupportsVisibilityBuffer());
    CHECK(dev->SupportsVisBufBindlessSm66());

    // Build meshlet cube + off-frustum cube to verify GPU task frustum culling
    std::vector<GpuVertex> cv;
    std::vector<uint32_t> ci;
    WinMakeCube(60.0f, 220, 140, 80, cv, ci);
    std::vector<FVector3f> pos(cv.size());
    std::vector<FVector3f> nrm(cv.size());
    std::vector<FVector2f> uvs(cv.size());
    std::vector<FColor> cols(cv.size());
    for (size_t i = 0; i < cv.size(); ++i) {
        pos[i] = FVector3f(cv[i].pos[0], cv[i].pos[1], cv[i].pos[2]);
        nrm[i] = FVector3f(cv[i].normal[0] / 32767.f, cv[i].normal[1] / 32767.f, cv[i].normal[2] / 32767.f);
        uvs[i] = FVector2f(cv[i].u, cv[i].v);
        cols[i] = FColor(cv[i].color[0], cv[i].color[1], cv[i].color[2], 255);
    }
    FVioMeshletMesh mm;
    BuildMeshlets(pos.data(), static_cast<uint32_t>(pos.size()),
                  ci.data(), static_cast<uint32_t>(ci.size()), mm, 64, 128);
    mm.lod_positions = pos;
    mm.lod_normals = nrm;
    mm.lod_uvs = uvs;
    mm.lod_colors = cols;
    CHECK(!mm.meshlets.empty());

    Uuid7 cube_id = Uuid7::New();
    CHECK(dev->UploadStaticMesh(cube_id, cv.data(), static_cast<uint32_t>(cv.size()),
                                ci.data(), static_cast<uint32_t>(ci.size()), 1u));
    CHECK(dev->UploadMeshletMesh(cube_id, mm));

    // Simple camera at (-300, 0, 120) looking at (0, 0, 60)
    GpuFrameConstants fc{};
    const FVector eye(-300.0, 0.0, 120.0);
    const FVector target(0.0, 0.0, 60.0);
    const GpuMat4 view_m = MakeLookAtMatrixZUp(eye, target, FVector(0.0, 0.0, 1.0));
    const GpuMat4 proj_m = MakePerspectiveMatrixZUp(60.0f, 1280.f / 720.f, 5.0f, 50000.0f);
    fc.view_proj = MultiplyMat4(proj_m, view_m);
    fc.inv_view_proj = InvertMat4(fc.view_proj);
    fc.prev_view_proj = fc.view_proj;
    fc.camera_pos[0] = static_cast<float>(eye.X);
    fc.camera_pos[1] = static_cast<float>(eye.Y);
    fc.camera_pos[2] = static_cast<float>(eye.Z);
    fc.sun_dir[0] = -0.4f; fc.sun_dir[1] = 0.3f; fc.sun_dir[2] = 0.86f; fc.sun_dir[3] = 3.0f;
    fc.sun_color[0] = fc.sun_color[1] = fc.sun_color[2] = fc.sun_color[3] = 1.0f;
    fc.sky_color[0] = 0.3f; fc.sky_color[1] = 0.5f; fc.sky_color[2] = 0.9f; fc.sky_color[3] = 1.0f;
    fc.scene_tint[0] = fc.scene_tint[1] = fc.scene_tint[2] = fc.scene_tint[3] = 1.0f;

    std::vector<RenderDrawItem> draws(16);
    for (size_t i = 0; i < draws.size(); ++i) {
        draws[i].mesh_id = cube_id;
        // First 8 draws on-screen, last 8 far behind camera (culled by GPU visbuf_build_tasks_cs)
        const float px = (i < 8) ? 0.0f : -5000.0f;
        const float py = (i < 8) ? (static_cast<float>(static_cast<int>(i) - 4) * 90.0f) : 0.0f;
        draws[i].uniforms.model = WinMakeTranslate(px, py, 60.0f);
        draws[i].uniforms.base_color[0] = 0.85f; draws[i].uniforms.base_color[1] = 0.55f;
        draws[i].uniforms.base_color[2] = 0.30f; draws[i].uniforms.base_color[3] = 1.0f;
        draws[i].uniforms.material_params[0] = 0.35f;
        draws[i].uniforms.material_params[1] = 0.1f;
    }

    dev->SetVisibilityBufferEnabled(true);

    // 1. SM 6.6 ResourceDescriptorHeap bindless path
    dev->SetVisBufBindlessSm66Enabled(true);
    CHECK(dev->IsVisBufBindlessSm66Enabled());
    CHECK(dev->RenderFrame(fc, draws, {}, nullptr)); // warmup (allocates persistent pools once)
    CHECK(dev->RenderFrame(fc, draws, {}, nullptr)); // steady-state (0 transient allocs)
    const GpuVisBufStats st66 = dev->LastVisBufStats();
    CHECK(st66.sm66_bindless_active);
    CHECK(st66.gpu_indirect_tasks);
    CHECK_EQ(st66.transient_allocs_last_frame, 0u);
    CHECK_EQ(st66.persistent_pool_meshes, 1u);
    CHECK(st66.sw_tris_rasterized > 0u);
    CHECK(st66.visbuf_pixels_shaded > 0u);
    CHECK(st66.tasks_culled > 0u);
    std::vector<uint8_t> img66; int w66 = 0, h66 = 0;
    CHECK(dev->ReadbackColorRGBA8(img66, w66, h66));

    // 2. SM 6.5 bounded descriptor-table fallback path
    dev->SetVisBufBindlessSm66Enabled(false);
    CHECK(!dev->IsVisBufBindlessSm66Enabled());
    CHECK(dev->RenderFrame(fc, draws, {}, nullptr));
    const GpuVisBufStats st65 = dev->LastVisBufStats();
    CHECK(!st65.sm66_bindless_active);
    CHECK(st65.gpu_indirect_tasks);
    CHECK_EQ(st65.transient_allocs_last_frame, 0u);
    CHECK_EQ(st65.sw_tris_rasterized, st66.sw_tris_rasterized);
    CHECK_EQ(st65.visbuf_pixels_shaded, st66.visbuf_pixels_shaded);
    std::vector<uint8_t> img65; int w65 = 0, h65 = 0;
    CHECK(dev->ReadbackColorRGBA8(img65, w65, h65));
    CHECK_EQ(w66, w65);
    CHECK_EQ(h66, h65);
    CHECK_EQ(img66.size(), img65.size());
    int max_diff = 0;
    for (size_t i = 0; i < img66.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(int(img66[i]) - int(img65[i])));
    }
    CHECK(max_diff <= 2);

    // 3. Steady-state 20-frame performance check on SM 6.6 path (< 10 ms/frame vs legacy 215.9 ms)
    dev->SetVisBufBindlessSm66Enabled(true);
    const auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < 20; ++f) {
        CHECK(dev->RenderFrame(fc, draws, {}, nullptr));
    }
    const double avg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    double vb_gpu_ms = 0.0;
    double total_gpu_ms = 0.0;
    std::string pass_summary;
    for (const auto& pt : dev->LastPassTimings()) {
        total_gpu_ms += pt.gpu_ms;
        if (pt.name == "VioVisBuf_SW_Classify_Shade") vb_gpu_ms = pt.gpu_ms;
        pass_summary += " " + pt.name + "=" + std::to_string(pt.gpu_ms).substr(0, 5) + "ms";
    }
    std::printf("  [DX12 VisBuf SM6.6] avg=%.2fms/frame last_frame_gpu=%.3fms vb_gpu=%.3fms total_gpu=%.3fms vis_tasks=%u culled=%u tris=%u shaded_px=%u allocs=%u max_diff_vs_sm65=%d\n",
                avg_ms, dev->LastFrameGpuMs(), vb_gpu_ms, total_gpu_ms, st66.meshlets_sw, st66.tasks_culled, st66.sw_tris_rasterized,
                st66.visbuf_pixels_shaded, st66.transient_allocs_last_frame, max_diff);
    std::printf("  [DX12 VisBuf Passes]%s\n", pass_summary.c_str());
    CHECK(avg_ms < 10.0);

    dev->Shutdown();
}

OOO_TEST(WindowsNative_Dx12GpuSceneRing100kDirtyStreaming) {
    DX12DeviceInfo info = QueryDX12DeviceInfo();
    if (!info.available) {
        OOO_SKIP_TEST("WindowsNative_Dx12GpuSceneRing100kDirtyStreaming: no live hardware DX12 GPU");
    }

    auto dev = CreateDX12RHIDevice();
    CHECK(dev != nullptr);
    CHECK(dev->Initialize(320, 180, true, nullptr));

    constexpr uint32_t kInstanceCount = 100000u;
    FVioGpuSceneBuffer scene;
    scene.Reserve(kInstanceCount);
    std::vector<Uuid7> ids(kInstanceCount);
    for (uint32_t i = 0; i < kInstanceCount; ++i) {
        ids[i] = Uuid7::New();
        scene.UpsertInstance(ids[i],
                             FTransform(FRotator::ZeroRotator, FVector(static_cast<double>(i % 500u) * 100.0,
                                                                       static_cast<double>(i / 500u) * 100.0, 0.0)),
                             FVector::ZeroVector, 50.0f, i & 7u, i & 3u, i + 1u);
    }

    // Initial full upload (100k * 128B = ~12.8 MB)
    CHECK(dev->SyncGpuSceneBuffer(scene));
    const GpuSceneRingStats s0 = dev->LastGpuSceneRingStats();
    CHECK(s0.capacity_instances >= kInstanceCount);
    CHECK_EQ(s0.active_instances, kInstanceCount);
    CHECK_EQ(s0.last_dirty_instances, kInstanceCount);
    CHECK(s0.srv_descriptor_index > 0u);
    const uint32_t stable_srv = s0.srv_descriptor_index;

    // 250 dirty updates across 150 frames (~16.78 MiB total > 16 MiB ring -> forces ring wraparound without descriptor leaks)
    uint64_t total_dirty_mutated = 0;
    for (uint32_t f = 0; f < 150u; ++f) {
        const uint32_t base = (f * 250u) % kInstanceCount;
        for (uint32_t k = 0; k < 250u; ++k) {
            const uint32_t idx = (base + k) % kInstanceCount;
            CHECK(scene.UpdateTransform(ids[idx], FTransform(FRotator::ZeroRotator,
                                                             FVector(static_cast<double>(idx % 500u) * 100.0,
                                                                     static_cast<double>(idx / 500u) * 100.0,
                                                                     static_cast<double>(f + 1u) * 5.0))));
        }
        total_dirty_mutated += 250u;
        CHECK(dev->SyncGpuSceneBuffer(scene));
        const GpuSceneRingStats sf = dev->LastGpuSceneRingStats();
        CHECK_EQ(sf.srv_descriptor_index, stable_srv);
        CHECK_EQ(sf.last_dirty_instances, 250u);
        CHECK(sf.last_dirty_ranges <= 2u);
    }

    const GpuSceneRingStats s_end = dev->LastGpuSceneRingStats();
    CHECK_EQ(s_end.total_dirty_uploads, kInstanceCount + total_dirty_mutated);
    CHECK(s_end.ring_bytes_uploaded > 16ULL * 1024ULL * 1024ULL);
    CHECK(s_end.ring_wraps >= 1u);
    std::printf("  [DX12 GpuScene Ring] cap=%u active=%u total_uploads=%llu ring_mb=%.2f wraps=%u srv=%u\n",
                s_end.capacity_instances, s_end.active_instances,
                static_cast<unsigned long long>(s_end.total_dirty_uploads),
                static_cast<double>(s_end.ring_bytes_uploaded) / (1024.0 * 1024.0),
                s_end.ring_wraps, s_end.srv_descriptor_index);

    dev->Shutdown();
}

OOO_TEST(WindowsNative_Vulkan13Win32SwapchainAndCudaInterop) {
    OOO_SKIP_IF_NO_VULKAN_GPU("WindowsNative_Vulkan13Win32SwapchainAndCudaInterop");
    // 1. Live NVIDIA Vulkan 1.3 SPIR-V + VK_KHR_win32_surface swapchain presentation
    PlatformWindow win;
    const bool win_ok = win.Create("ooo-engine Vulkan Win32 Test", 320, 180, false);
    CHECK(win_ok);
    auto vk = CreateVulkanRHIDevice();
    CHECK(vk != nullptr);
    CHECK(vk->Initialize(320, 180, false, win.GetNativeHandle()));
    const VulkanRuntimeStats st0 = GetVulkanRuntimeStats(vk.get());
    CHECK(st0.hardware_active);
    CHECK(st0.spirv_modules_compiled >= 4u);

    GpuFrameConstants fc{};
    fc.view_proj.m[0] = 1.f; fc.view_proj.m[5] = 1.f; fc.view_proj.m[10] = 1.f; fc.view_proj.m[15] = 1.f;
    fc.inv_view_proj = fc.view_proj; fc.prev_view_proj = fc.view_proj;
    fc.sun_dir[2] = 1.f; fc.sun_dir[3] = 3.f;
    fc.sun_color[0] = fc.sun_color[1] = fc.sun_color[2] = fc.sun_color[3] = 1.f;
    fc.sky_color[0] = 0.3f; fc.sky_color[1] = 0.55f; fc.sky_color[2] = 0.9f;
    fc.scene_tint[0] = fc.scene_tint[1] = fc.scene_tint[2] = fc.scene_tint[3] = 1.f;
    CHECK(vk->RenderFrame(fc, {}, {}, nullptr));
    const VulkanRuntimeStats st1 = GetVulkanRuntimeStats(vk.get());
    CHECK(st1.swapchain_presents >= 1u);
    vk->Shutdown();
    win.Destroy();

#ifdef OOO_ENABLE_CUDA
    // 2. Zero-copy Vulkan 1.3 <-> CUDA external memory + timeline semaphore interop
    float max_err = 999.0f;
    CHECK(VerifyVulkanCudaExternalInterop(128u, &max_err));
    CHECK(max_err < 1e-4f);
    std::printf("  [Win32 Vulkan1.3] spirv=%u presents=%u vk_cuda_interop_max_err=%.6f\n",
                st1.spirv_modules_compiled, st1.swapchain_presents, max_err);
#endif
}

OOO_TEST(WindowsNative_InputHotReloadWasapiAndMediaFoundation) {
    // 1. Windowed PlatformWindow: Raw Input (mouse/keyboard/HID gamepad), XInput, WGI probe, hot-plug messages
    {
        PlatformWindow win;
        const bool created = win.Create("ooo-win-input-diag", 320, 180, false);
        CHECK(created);
        if (created) {
            const PlatformInputDiagnostics d0 = win.GetInputDiagnostics();
            std::printf("  [Win32 Input] raw_mouse=%d raw_kb=%d raw_gp=%d xinput=%d wgi=%d gp_count=%u\n",
                        d0.raw_mouse_registered ? 1 : 0, d0.raw_keyboard_registered ? 1 : 0,
                        d0.raw_gamepad_registered ? 1 : 0, d0.xinput_loaded ? 1 : 0,
                        d0.wgi_available ? 1 : 0, d0.connected_gamepads);
            CHECK(d0.raw_mouse_registered);
            CHECK(d0.raw_keyboard_registered);
            CHECK(d0.raw_gamepad_registered);
            CHECK(d0.xinput_loaded);

            void* hwnd = win.GetNativeHandle();
            CHECK(hwnd != nullptr);
            PlatformWindow::DispatchWin32Message(hwnd, WM_INPUT_DEVICE_CHANGE, GIDC_ARRIVAL, 0);
            PlatformWindow::DispatchWin32Message(hwnd, WM_INPUT_DEVICE_CHANGE, GIDC_REMOVAL, 0);
            const PlatformInputDiagnostics d1 = win.GetInputDiagnostics();
            CHECK(d1.hotplug_events >= 2u);

            UWorld* w = NewObject<UWorld>(nullptr, TEXT("WinInputDiagWorld"));
            APlayerController* pc = w->SpawnActor<APlayerController>();
            PlatformWindow::DispatchWin32Message(hwnd, WM_KEYDOWN, 'W', 0);
            win.PumpEvents(pc);
            PlatformWindow::DispatchWin32Message(hwnd, WM_KEYUP, 'W', 0);

            GamepadInputState gs{};
            gs.left_x = -0.8f; gs.left_y = 0.9f; gs.face_bottom = true; gs.right_trigger = 0.9f;
            GamepadPrevState prev{};
            ApplyGamepadStateToPlayerController(pc, gs, prev, 0.15f);
            CHECK(prev.move_fwd && prev.move_left && prev.face_bottom && prev.right_trigger);

            // Deadzone rejection check
            GamepadInputState gz{};
            gz.left_x = 0.05f; gz.left_y = -0.04f;
            ApplyGamepadStateToPlayerController(pc, gz, prev, 0.15f);
            CHECK(!prev.move_fwd && !prev.move_left && !prev.move_right);

            win.Destroy();
        }
    }

    // 2. 3x consecutive BuildProject + FVioModuleHotReloader::ReloadProjectModule (shadow DLL + PDB copy, zero locks)
    {
        const fs::path proj_dir = ooo_test::TempFilePath("ooo_win_hotreload_3x");
        std::error_code ec;
        fs::remove_all(proj_dir, ec);
        const fs::path src_dir = proj_dir / "Source" / "HotMod";
        fs::create_directories(src_dir, ec);
        const fs::path uproj = proj_dir / "HotProj.uproject";
        const fs::path cpp_file = src_dir / "HotMod.cpp";
        {
            std::ofstream up(uproj, std::ios::trunc);
            up << "{\"FileVersion\":3,\"Modules\":[{\"Name\":\"HotMod\",\"Type\":\"Runtime\"}]}\n";
        }

        UWorld* w = NewObject<UWorld>(nullptr, FName(TEXT("WinHotReloadWorld")));
        AActor* act = w->SpawnActor<AActor>(FVector(10.0, 20.0, 30.0), FRotator(0.0, 45.0, 0.0));
        act->SetRootComponent(act->CreateDefaultSubobject<USceneComponent>(FName(TEXT("Root"))));
        act->SetActorLocationAndRotation(FVector(10.0, 20.0, 30.0), FRotator(0.0, 45.0, 0.0));

        FVioModuleHotReloader mhr;
        std::set<std::string> seen_paths;
        for (int iter = 1; iter <= 3; ++iter) {
            {
                std::ofstream cpp(cpp_file, std::ios::trunc);
                cpp << "extern \"C\" __declspec(dllexport) int HotReloadTestVersion() { return " << iter << "; }\n";
            }
            const auto rep = mhr.ReloadProjectModule(uproj.string(), w);
            if (!rep.ok) {
                std::printf("  [Win32 HotReload iter=%d] error: %s\n", iter, rep.error.c_str());
            }
            CHECK(rep.ok);
            CHECK(!rep.rolled_back);
            CHECK_EQ(rep.version, static_cast<uint32_t>(iter));
            CHECK(rep.restored_actors >= 1u);
            CHECK(!rep.active_dylib_path.empty());
            CHECK(seen_paths.insert(rep.active_dylib_path).second);
            CHECK(rep.active_dylib_path.find(".ooo_shadow") != std::string::npos);

            fs::path shadow_pdb = fs::path(rep.active_dylib_path);
            shadow_pdb.replace_extension(".pdb");
            CHECK(fs::is_regular_file(shadow_pdb, ec));

            // Load the shadow DLL and verify the freshly compiled version symbol
            const std::string p_utf8 = rep.active_dylib_path;
            const int wlen = MultiByteToWideChar(CP_UTF8, 0, p_utf8.c_str(), -1, nullptr, 0);
            std::wstring p_w(wlen > 0 ? static_cast<size_t>(wlen - 1) : 0, L'\0');
            if (wlen > 1) MultiByteToWideChar(CP_UTF8, 0, p_utf8.c_str(), -1, p_w.data(), wlen);
            HMODULE hm = LoadLibraryW(p_w.c_str());
            CHECK(hm != nullptr);
            if (hm) {
                using VerFn = int (*)();
                auto fn = reinterpret_cast<VerFn>(GetProcAddress(hm, "HotReloadTestVersion"));
                CHECK(fn != nullptr);
                if (fn) CHECK_EQ(fn(), iter);
                FreeLibrary(hm);
            }
            CHECK((act->GetActorLocation() - FVector(10.0, 20.0, 30.0)).Size() < 1e-3);
        }
        std::printf("  [Win32 HotReload] 3x reload passed with unique shadow DLLs + PDBs\n");
        fs::remove_all(proj_dir, ec);
    }

    // 3. WASAPI 48 kHz backend query + start/stop
    {
        auto backends = AudioEngine::QueryAvailableBackends();
        bool found_wasapi = false;
        for (const auto& b : backends) {
            if (b.backend == EVioAudioBackend::WASAPI) found_wasapi = true;
        }
        CHECK(found_wasapi);
        auto& ae = AudioEngine::Get();
        (void)ae.SelectBackend(EVioAudioBackend::WASAPI);
        (void)ae.StartOutputDevice();
        ae.StopOutputDevice();
        CHECK(ae.SelectBackend(EVioAudioBackend::Null));
    }

    // 4. Media Foundation H.264 MP4 encode + decode round-trip
    {
        const int VW = 160, VH = 96;
        std::vector<FVioVideoFrame> src(6);
        for (int f = 0; f < 6; ++f) {
            src[f].Width = VW; src[f].Height = VH;
            src[f].RGBA8.resize(static_cast<size_t>(VW * VH * 4), 255u);
            for (int y = 0; y < VH; ++y) {
                for (int x = 0; x < VW; ++x) {
                    const size_t o = static_cast<size_t>((y * VW + x) * 4);
                    src[f].RGBA8[o + 0] = static_cast<uint8_t>((f < 3) ? 200 : 30);
                    src[f].RGBA8[o + 1] = static_cast<uint8_t>((x * 2) % 255);
                    src[f].RGBA8[o + 2] = static_cast<uint8_t>((f < 3) ? 30 : 210);
                    src[f].RGBA8[o + 3] = 255u;
                }
            }
        }
        const std::string mp4 = ooo_test::TempFilePath("ooo_win_mf_b2_roundtrip.mp4");
        std::error_code ec;
        fs::remove(mp4, ec);
        if (EncodeTestMp4VideoHardware(mp4, src, 30.0f)) {
            CHECK(fs::is_regular_file(mp4, ec) && fs::file_size(mp4) > 512u);
            std::vector<FVioVideoFrame> dec;
            float fps = 0.0f;
            CHECK(DecodeVideoFileHardware(mp4, dec, fps, 16));
            CHECK(dec.size() >= 3u);
            CHECK_EQ(dec[0].Width, VW);
            CHECK_EQ(dec[0].Height, VH);
            std::printf("  [Win32 MediaFoundation] encoded+decoded %zu frames (%dx%d %.1ffps)\n",
                        dec.size(), dec[0].Width, dec[0].Height, fps);
        } else if (ooo_test::RequireLiveGpu()) {
            CHECK(false);
        } else {
            std::printf("  [SKIP] Media Foundation H.264 MFT unavailable on host\n");
        }
        fs::remove(mp4, ec);
    }
}

// ============================================================================
// Issue #13: DX12 Debug Layer, GPU-Based Validation (GBV) & Agility SDK Audit
// ============================================================================
OOO_TEST(WindowsNative_Dx12DebugLayerAndGbvValidation) {
    auto saveEnv = [](const char* name) -> std::string {
        const char* v = std::getenv(name);
        return v ? std::string(v) : std::string();
    };
    const bool had_dbg = (std::getenv("OOO_DX12_DEBUG") != nullptr);
    const bool had_gbv = (std::getenv("OOO_DX12_GBV") != nullptr);
    const bool had_req = (std::getenv("OOO_DX12_REQUIRE_DEBUG") != nullptr);
    const std::string prev_dbg = saveEnv("OOO_DX12_DEBUG");
    const std::string prev_gbv = saveEnv("OOO_DX12_GBV");
    const std::string prev_req = saveEnv("OOO_DX12_REQUIRE_DEBUG");

    struct EnvGuard {
        bool hd, hg, hr;
        std::string pd, pg, pr;
        ~EnvGuard() {
            _putenv_s("OOO_DX12_DEBUG", hd ? pd.c_str() : "");
            _putenv_s("OOO_DX12_GBV", hg ? pg.c_str() : "");
            _putenv_s("OOO_DX12_REQUIRE_DEBUG", hr ? pr.c_str() : "");
        }
    } guard{had_dbg, had_gbv, had_req, prev_dbg, prev_gbv, prev_req};

    _putenv_s("OOO_DX12_DEBUG", "1");
    _putenv_s("OOO_DX12_GBV", "1");
    _putenv_s("OOO_DX12_REQUIRE_DEBUG", "");

    auto dev = CreateDX12RHIDevice();
    CHECK(dev != nullptr);
    CHECK(dev->Initialize(320, 180, true, nullptr));

    const DX12ValidationDiagnostics init_diag = GetLastDX12ValidationDiagnostics();
    std::printf("  [DX12Debug] debug=%d gbv=%d agility_factory=%d errs=%u warns=%u last_hr=0x%08X\n",
                init_diag.debug_layer_active ? 1 : 0,
                init_diag.gbv_active ? 1 : 0,
                init_diag.agility_sdk_factory_active ? 1 : 0,
                init_diag.validation_errors,
                init_diag.validation_warnings,
                init_diag.last_debug_hresult);

    if (init_diag.debug_layer_active) {
        CHECK(init_diag.gbv_active);
        CHECK_EQ(init_diag.validation_errors, 0u);

        // Render a real frame with a cube + directional light under live Debug Layer + GBV
        std::vector<GpuVertex> verts;
        std::vector<uint32_t> idxs;
        WinMakeCube(50.0f, 200, 140, 80, verts, idxs);
        RenderDrawItem item{};
        item.mesh_id = Uuid7::New();
        item.uniforms.model = WinMakeTranslate(0.0f, 0.0f, 50.0f);
        item.uniforms.base_color[0] = 0.8f; item.uniforms.base_color[1] = 0.55f;
        item.uniforms.base_color[2] = 0.3f; item.uniforms.base_color[3] = 1.0f;
        item.uniforms.material_params[0] = 0.5f; item.uniforms.material_params[1] = 0.0f;
        item.uniforms.material_params[2] = 0.0f; item.uniforms.material_params[3] = 0.0f;
        item.vertices = verts.data();
        item.vertex_count = static_cast<uint32_t>(verts.size());
        item.indices = idxs.data();
        item.index_count = static_cast<uint32_t>(idxs.size());
        item.cast_shadow = true;
        item.in_shadow_range = true;

        GpuFrameConstants fc{};
        fc.view_proj = WinMakeIdentity();
        fc.sun_dir[0] = 0.4f; fc.sun_dir[1] = 0.3f; fc.sun_dir[2] = 0.86f; fc.sun_dir[3] = 3.0f;
        fc.sun_color[0] = 1.0f; fc.sun_color[1] = 0.96f; fc.sun_color[2] = 0.90f; fc.sun_color[3] = 1.0f;
        fc.sky_color[0] = 0.4f; fc.sky_color[1] = 0.6f; fc.sky_color[2] = 0.9f; fc.sky_color[3] = 1.0f;
        fc.scene_tint[0] = 1.0f; fc.scene_tint[1] = 1.0f; fc.scene_tint[2] = 1.0f; fc.scene_tint[3] = 1.0f;
        CHECK(dev->RenderFrame(fc, {item}, {}, nullptr));
        CHECK(dev->RenderFrameAAA(fc, {}, {item}, {}, {}, nullptr));
        {
            GpuOceanFftParams op{};
            op.grid_size = 16u;
            std::vector<float> fft_out;
            CHECK(dev->StepOceanFftGpu(op, fft_out));
            CHECK_EQ(fft_out.size(), 16u * 16u * 4u);
        }

        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
        dev->Shutdown();

        const DX12ValidationDiagnostics end_diag = GetLastDX12ValidationDiagnostics();
        CHECK_EQ(end_diag.validation_errors, 0u);
        CHECK_EQ(GetLastDX12ValidationErrorCount(), 0u);
        std::printf("  [DX12Debug] Live Debug+GBV frame + Shutdown() audit complete: errs=%u warns=%u\n",
                    end_diag.validation_errors, end_diag.validation_warnings);
    } else {
        dev->Shutdown();
        CHECK(init_diag.last_debug_hresult != 0u);
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "DX12 Debug Layer unavailable (hr=0x%08X); install Windows Graphics Tools or Agility SDK debug layer",
                      init_diag.last_debug_hresult);
        OOO_SKIP_TEST(msg);
    }
}

#endif // _WIN32
