#ifdef _WIN32

#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooovio/audio.h"
#include "ooovio/bvh.h"
#include "ooovio/hot_reload.h"
#include "ooovio/rhi.h"
#include "ooovio/rhi_cuda.h"
#include "ooovio/rhi_dx12.h"
#include "ooovio/rhi_vulkan.h"
#include "ooovio/vio_media.h"
#include "ooovio/vio_meshlet.h"
#include "ooovio/vio_pcg.h"
#include "ooovio/vio_script_x64_jit.h"
#include "ooovio/vio_sdf_gi.h"
#include "ooovio/vio_vsm.h"
#include "ooovio/window.h"

#include "ue/Engine/World.h"
#include "ue/GameFramework/PlayerController.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace ooovio;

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
OOOVIO_TEST(WindowsNative_Dx12CapabilitiesAndAAAFeatures) {
    DX12DeviceInfo info = QueryDX12DeviceInfo();
    const bool hw_gpu = info.available;
    if (!hw_gpu) {
        if (ooovio_test::RequireLiveGpu()) {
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

    const std::string cache_dir = ooovio_test::TempFilePath("ooovio_win_native_dxil_cache");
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

    const std::string png_out = ooovio_test::ArtifactDir() + "/win_native_dx12_1280x720.png";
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
#ifdef OOOVIO_ENABLE_CUDA
OOOVIO_TEST(WindowsNative_CudaRealKernelsAndInterop) {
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
OOOVIO_TEST(WindowsNative_AudioMediaWindowWatcherJit) {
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
        const std::string mp4 = ooovio_test::TempFilePath("ooovio_win_mf_roundtrip.mp4");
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
        } else if (ooovio_test::RequireLiveGpu()) {
            CHECK(false);
        } else {
            std::printf("  [SKIP] Media Foundation H.264 MFT unavailable on host\n");
        }
        fs::remove(mp4, ec);
    }

    // 3. Win32 PlatformWindow + XInput gamepad mapping
    {
        PlatformWindow win;
        CHECK(win.Create("ooovio-win-test", 320, 180, true));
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
        const std::string fpath = ooovio_test::TempFilePath("ooovio_win_watcher_test.hlsl");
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

OOOVIO_TEST(WindowsNative_Vulkan13Win32SwapchainAndCudaInterop) {
    OOOVIO_SKIP_IF_NO_VULKAN_GPU("WindowsNative_Vulkan13Win32SwapchainAndCudaInterop");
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

#ifdef OOOVIO_ENABLE_CUDA
    // 2. Zero-copy Vulkan 1.3 <-> CUDA external memory + timeline semaphore interop
    float max_err = 999.0f;
    CHECK(VerifyVulkanCudaExternalInterop(128u, &max_err));
    CHECK(max_err < 1e-4f);
    std::printf("  [Win32 Vulkan1.3] spirv=%u presents=%u vk_cuda_interop_max_err=%.6f\n",
                st1.spirv_modules_compiled, st1.swapchain_presents, max_err);
#endif
}

#endif // _WIN32
