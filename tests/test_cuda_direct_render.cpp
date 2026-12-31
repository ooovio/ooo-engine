#include "test_framework.h"
#include "ooovio/rhi.h"
#include "ooovio/rhi_cuda.h"
#ifdef _WIN32
#include "ooovio/rhi_dx12.h"
#endif

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace ooovio;

static GpuMat4 CudaTestIdentity() {
    GpuMat4 m{};
    m.m[0] = m.m[5] = m.m[10] = m.m[15] = 1.0f;
    return m;
}

static GpuMat4 CudaTestTranslate(float x, float y, float z) {
    GpuMat4 m = CudaTestIdentity();
    m.m[12] = x; m.m[13] = y; m.m[14] = z;
    return m;
}

static void CudaTestMakeBox(float hx, float hy, float hz, uint8_t r, uint8_t g, uint8_t b,
                            std::vector<GpuVertex>& out_v, std::vector<uint32_t>& out_i) {
    out_v.clear(); out_i.clear();
    struct Face { float n[3]; float p[4][3]; };
    const Face faces[6] = {
        {{ 0, 0, 1}, {{-hx,-hy, hz},{ hx,-hy, hz},{ hx, hy, hz},{-hx, hy, hz}}},
        {{ 0, 0,-1}, {{-hx, hy,-hz},{ hx, hy,-hz},{ hx,-hy,-hz},{-hx,-hy,-hz}}},
        {{ 1, 0, 0}, {{ hx,-hy,-hz},{ hx, hy,-hz},{ hx, hy, hz},{ hx,-hy, hz}}},
        {{-1, 0, 0}, {{-hx, hy,-hz},{-hx,-hy,-hz},{-hx,-hy, hz},{-hx, hy, hz}}},
        {{ 0, 1, 0}, {{ hx, hy,-hz},{-hx, hy,-hz},{-hx, hy, hz},{ hx, hy, hz}}},
        {{ 0,-1, 0}, {{-hx,-hy,-hz},{ hx,-hy,-hz},{ hx,-hy, hz},{-hx,-hy, hz}}},
    };
    const float uvs[4][2] = {{0.f, 0.f}, {1.f, 0.f}, {1.f, 1.f}, {0.f, 1.f}};
    for (int f = 0; f < 6; ++f) {
        const uint32_t base = static_cast<uint32_t>(out_v.size());
        for (int k = 0; k < 4; ++k) {
            GpuVertex v{};
            v.pos[0] = faces[f].p[k][0]; v.pos[1] = faces[f].p[k][1]; v.pos[2] = faces[f].p[k][2];
            v.u = uvs[k][0]; v.v = uvs[k][1];
            v.normal[0] = PackSNorm16(faces[f].n[0]);
            v.normal[1] = PackSNorm16(faces[f].n[1]);
            v.normal[2] = PackSNorm16(faces[f].n[2]);
            v.color[0] = r; v.color[1] = g; v.color[2] = b; v.color[3] = 255u;
            out_v.push_back(v);
        }
        out_i.push_back(base + 0); out_i.push_back(base + 1); out_i.push_back(base + 2);
        out_i.push_back(base + 0); out_i.push_back(base + 2); out_i.push_back(base + 3);
    }
}

static float PixelLuma(const std::vector<uint8_t>& rgba, int w, int x, int y) {
    const size_t o = static_cast<size_t>(y * w + x) * 4u;
    return 0.2126f * rgba[o + 0] + 0.7152f * rgba[o + 1] + 0.0722f * rgba[o + 2];
}

} // namespace

OOOVIO_TEST(CudaDirectRender_PbrShadowVisBufReadbackAndPng) {
    CudaDeviceInfo cinfo = QueryCudaDeviceInfo();
    if (!cinfo.available) {
        OOOVIO_SKIP_TEST("CudaDirectRender_PbrShadowVisBufReadbackAndPng: no live CUDA GPU on host");
    }

    auto dev = CreateCudaRHIDevice();
    CHECK(dev != nullptr);
    const int W = 640, H = 360;
    CHECK(dev->Initialize(W, H, true, nullptr));
    CHECK(dev->SupportsVisibilityBuffer());

    // Build ground plane + hero cube + checker albedo texture
    std::vector<GpuVertex> fv, cv;
    std::vector<uint32_t> fi, ci;
    CudaTestMakeBox(600.f, 600.f, 8.f, 175, 178, 185, fv, fi);
    CudaTestMakeBox(65.f, 65.f, 65.f, 235, 225, 210, cv, ci);

    const int TW = 64, TH = 64;
    std::vector<uint8_t> checker(static_cast<size_t>(TW * TH * 4), 255u);
    for (int y = 0; y < TH; ++y) {
        for (int x = 0; x < TW; ++x) {
            const bool hi = (((x / 8) + (y / 8)) & 1) == 0;
            const size_t o = static_cast<size_t>((y * TW + x) * 4);
            checker[o + 0] = hi ? 225 : 90;
            checker[o + 1] = hi ? 130 : 120;
            checker[o + 2] = hi ? 75  : 205;
            checker[o + 3] = 255;
        }
    }

    Uuid7 fid = Uuid7::New(), cid = Uuid7::New(), tid = Uuid7::New();
    CHECK(dev->UploadStaticMesh(fid, fv.data(), static_cast<uint32_t>(fv.size()), fi.data(), static_cast<uint32_t>(fi.size()), 1u));
    CHECK(dev->UploadStaticMesh(cid, cv.data(), static_cast<uint32_t>(cv.size()), ci.data(), static_cast<uint32_t>(ci.size()), 1u));
    CHECK(dev->UploadTextureRGBA8(tid, TW, TH, checker.data()));

    GpuFrameConstants fc{};
    const FVector eye(-360.0, -210.0, 175.0);
    const FVector target(0.0, 0.0, 55.0);
    const GpuMat4 V = MakeLookAtMatrixZUp(eye, target, FVector(0.0, 0.0, 1.0));
    const GpuMat4 P = MakePerspectiveMatrixZUp(55.0f, static_cast<float>(W) / static_cast<float>(H), 5.0f, 50000.0f);
    fc.view_proj = MultiplyMat4(P, V);
    fc.inv_view_proj = InvertMat4(fc.view_proj);
    fc.prev_view_proj = fc.view_proj;
    const FVector sdir = FVector(0.55, 0.32, 0.77).GetSafeNormal();
    fc.cascade_view_proj[0] = MultiplyMat4(MakeOrthoMatrixZUp(420.0f, 10.0f, 2500.0f),
                                           MakeLookAtMatrixZUp(sdir * 800.0, FVector::ZeroVector, FVector(0.0, 0.0, 1.0)));
    fc.camera_pos[0] = static_cast<float>(eye.X);
    fc.camera_pos[1] = static_cast<float>(eye.Y);
    fc.camera_pos[2] = static_cast<float>(eye.Z);
    fc.sun_dir[0] = static_cast<float>(sdir.X);
    fc.sun_dir[1] = static_cast<float>(sdir.Y);
    fc.sun_dir[2] = static_cast<float>(sdir.Z);
    fc.sun_dir[3] = 3.2f;
    fc.sun_color[0] = 1.0f; fc.sun_color[1] = 0.94f; fc.sun_color[2] = 0.86f; fc.sun_color[3] = 1.15f;
    fc.sky_color[0] = 0.28f; fc.sky_color[1] = 0.54f; fc.sky_color[2] = 0.92f; fc.sky_color[3] = 0.0f;
    fc.scene_tint[0] = fc.scene_tint[1] = fc.scene_tint[2] = fc.scene_tint[3] = 1.0f;
    fc.shadow_params[0] = 1.0f; fc.shadow_params[1] = 0.004f; fc.shadow_params[2] = 1.0f / 1024.0f;
    fc.post_params[3] = 1.0f; // 1 point light
    fc.point_lights[0].pos_radius[0] = -140.f; fc.point_lights[0].pos_radius[1] = 110.f; fc.point_lights[0].pos_radius[2] = 130.f; fc.point_lights[0].pos_radius[3] = 600.f;
    fc.point_lights[0].color_inten[0] = 1.0f; fc.point_lights[0].color_inten[1] = 0.72f; fc.point_lights[0].color_inten[2] = 0.42f; fc.point_lights[0].color_inten[3] = 2.8f;

    std::vector<RenderDrawItem> draws(2);
    draws[0].mesh_id = fid;
    draws[0].actor_pick_id = 101u;
    draws[0].vertex_count = static_cast<uint32_t>(fv.size());
    draws[0].index_count = static_cast<uint32_t>(fi.size());
    draws[0].uniforms.model = CudaTestTranslate(0.f, 0.f, -8.f);
    draws[0].uniforms.base_color[0] = 0.65f; draws[0].uniforms.base_color[1] = 0.67f; draws[0].uniforms.base_color[2] = 0.70f; draws[0].uniforms.base_color[3] = 1.f;
    draws[0].uniforms.material_params[0] = 0.75f;
    draws[0].cast_shadow = false;

    draws[1].mesh_id = cid;
    draws[1].texture_id = tid;
    draws[1].actor_pick_id = 202u;
    draws[1].vertex_count = static_cast<uint32_t>(cv.size());
    draws[1].index_count = static_cast<uint32_t>(ci.size());
    draws[1].uniforms.model = CudaTestTranslate(0.f, 0.f, 65.f);
    draws[1].uniforms.base_color[0] = 1.f; draws[1].uniforms.base_color[1] = 1.f; draws[1].uniforms.base_color[2] = 1.f; draws[1].uniforms.base_color[3] = 1.f;
    draws[1].uniforms.material_params[0] = 0.35f;
    draws[1].uniforms.material_params[1] = 0.15f;
    draws[1].uniforms.material_params[3] = 1.0f;
    draws[1].cast_shadow = true;

    GpuHudQuad hud{};
    hud.x = 12.f; hud.y = 12.f; hud.w = 96.f; hud.h = 28.f;
    hud.r = 0.1f; hud.g = 0.9f; hud.b = 0.35f; hud.a = 0.95f;
    std::vector<GpuHudQuad> huds = {hud};

    CHECK(dev->RenderFrame(fc, draws, huds, nullptr));
    CHECK(dev->LastFrameGpuMs() > 0.0);
    CHECK(!dev->LastPassTimings().empty());

    std::vector<uint8_t> rgba;
    int rw = 0, rh = 0;
    CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
    CHECK_EQ(rw, W);
    CHECK_EQ(rh, H);
    CHECK_EQ(rgba.size(), static_cast<size_t>(W * H * 4));

    // Verify non-black, HUD green overlay blended, and distinct actor pick IDs
    const float luma_center = PixelLuma(rgba, W, W / 2, H / 2);
    const float luma_sky = PixelLuma(rgba, W, W / 2, 24);
    const size_t hud_off = static_cast<size_t>(24 * W + 40) * 4u;
    CHECK(luma_center > 20.0f);
    CHECK(luma_sky > 20.0f);
    CHECK(rgba[hud_off + 1u] > rgba[hud_off + 0u] + 80); // HUD green bar

    std::vector<uint32_t> picks;
    int pw = 0, ph = 0;
    CHECK(dev->ReadbackActorPickIds(picks, pw, ph));
    CHECK_EQ(pw, W);
    CHECK_EQ(ph, H);
    int cube_hits = 0, floor_hits = 0;
    for (uint32_t pid : picks) {
        if (pid == 202u) ++cube_hits;
        else if (pid == 101u) ++floor_hits;
    }
    CHECK(cube_hits > 1000);
    CHECK(floor_hits > 10000);

    // Save PNG & verify header
    const std::string png_path = ooovio_test::TempFilePath("ooovio_cuda_direct_test.png");
    std::error_code ec;
    fs::remove(png_path, ec);
    CHECK(dev->SaveLastFramePNG(png_path));
    CHECK(fs::is_regular_file(png_path, ec));
    CHECK(fs::file_size(png_path, ec) > 1024u);
    {
        std::ifstream pf(png_path, std::ios::binary);
        uint8_t sig[8]{};
        pf.read(reinterpret_cast<char*>(sig), 8);
        CHECK(sig[0] == 0x89u && sig[1] == 'P' && sig[2] == 'N' && sig[3] == 'G');
    }
    fs::remove(png_path, ec);

#ifdef _WIN32
    // Cross-backend visual parity check against DX12 (without HUD overlay for pure scene diff)
    DX12DeviceInfo dinfo = QueryDX12DeviceInfo();
    if (dinfo.available) {
        CHECK(dev->RenderFrame(fc, draws, {}, nullptr));
        std::vector<uint8_t> cuda_nohud;
        CHECK(dev->ReadbackColorRGBA8(cuda_nohud, rw, rh));

        auto dx = CreateDX12RHIDevice();
        if (dx && dx->Initialize(W, H, true, nullptr)) {
            CHECK(dx->UploadStaticMesh(fid, fv.data(), static_cast<uint32_t>(fv.size()), fi.data(), static_cast<uint32_t>(fi.size()), 1u));
            CHECK(dx->UploadStaticMesh(cid, cv.data(), static_cast<uint32_t>(cv.size()), ci.data(), static_cast<uint32_t>(ci.size()), 1u));
            CHECK(dx->UploadTextureRGBA8(tid, TW, TH, checker.data()));
            CHECK(dx->RenderFrame(fc, draws, {}, nullptr));
            std::vector<uint8_t> dx_rgba; int dw = 0, dh = 0;
            CHECK(dx->ReadbackColorRGBA8(dx_rgba, dw, dh));
            const auto diff = ComputeImageVisualDiff(cuda_nohud.data(), dx_rgba.data(), W, H);
            std::printf("  [CUDA vs DX12] ssim=%.4f psnr=%.2fdB mae=%.2f cube_px=%d floor_px=%d\n",
                        diff.ssim, diff.psnr_db, diff.mae, cube_hits, floor_hits);
            CHECK(diff.valid);
            CHECK(diff.ssim > 0.60);
            dx->Shutdown();
        }
    }
#endif

    // 1280x720 steady-state 30-frame benchmark (>60 FPS target)
    dev->Resize(1280, 720);
    const GpuMat4 P720 = MakePerspectiveMatrixZUp(55.0f, 1280.0f / 720.0f, 5.0f, 50000.0f);
    fc.view_proj = MultiplyMat4(P720, V);
    fc.inv_view_proj = InvertMat4(fc.view_proj);
    fc.prev_view_proj = fc.view_proj;
    CHECK(dev->RenderFrame(fc, draws, huds, nullptr)); // warmup
    const auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < 30; ++f) {
        CHECK(dev->RenderFrame(fc, draws, huds, nullptr));
    }
    const double avg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 30.0;
    const double fps = (avg_ms > 1e-6) ? (1000.0 / avg_ms) : 0.0;
    std::printf("  [CUDA Direct 1280x720] avg=%.2fms/frame last_gpu=%.3fms fps=%.1f\n",
                avg_ms, dev->LastFrameGpuMs(), fps);
    CHECK(avg_ms < 16.67);

    dev->Shutdown();
}
