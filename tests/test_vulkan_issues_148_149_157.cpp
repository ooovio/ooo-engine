#include "test_framework.h"
#include "test_platform_helpers.h"
#include "ooo/rhi.h"
#include "ooo/rhi_vulkan.h"
#include "ooo/vio_sdf_gi.h"
#include "ooo/material_compiler.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace ooo;

namespace {

GpuMat4 MakeIdentityMat() {
    GpuMat4 m{};
    m.m[0] = m.m[5] = m.m[10] = m.m[15] = 1.0f;
    return m;
}

GpuVertex MakeVert(float x, float y, float z,
                   float nx, float ny, float nz,
                   float u, float v,
                   float tx = 1.0f, float ty = 0.0f, float tz = 0.0f,
                   bool pack_tangent = false) {
    GpuVertex gv{};
    gv.pos[0] = x; gv.pos[1] = y; gv.pos[2] = z;
    gv.u = u; gv.v = v;
    gv.normal[0] = PackSNorm16(nx);
    gv.normal[1] = PackSNorm16(ny);
    gv.normal[2] = PackSNorm16(nz);
    gv.normal[3] = pack_tangent ? PackTangentAngleSNorm16(nx, ny, nz, tx, ty, tz, 1.0f) : 0;
    gv.color[0] = gv.color[1] = gv.color[2] = gv.color[3] = 255u;
    return gv;
}

// Horizontal quad in XY plane at z = z0, facing +Z.
void BuildFloorQuad(float half_xy, float z0, bool pack_tangent,
                    std::vector<GpuVertex>& verts, std::vector<uint32_t>& idxs) {
    verts = {
        MakeVert(-half_xy, -half_xy, z0, 0.f, 0.f, 1.f, 0.f, 0.f, 1.f, 0.f, 0.f, pack_tangent),
        MakeVert( half_xy, -half_xy, z0, 0.f, 0.f, 1.f, 1.f, 0.f, 1.f, 0.f, 0.f, pack_tangent),
        MakeVert( half_xy,  half_xy, z0, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f, 0.f, 0.f, pack_tangent),
        MakeVert(-half_xy,  half_xy, z0, 0.f, 0.f, 1.f, 0.f, 1.f, 1.f, 0.f, 0.f, pack_tangent),
    };
    idxs = {0u, 1u, 2u, 0u, 2u, 3u};
}

// Vertical wall in YZ plane at x = x0, facing -X (toward camera at negative X).
void BuildWallQuad(float x0, float half_y, float z_min, float z_max, bool pack_tangent,
                   std::vector<GpuVertex>& verts, std::vector<uint32_t>& idxs) {
    // Tangent along +Y, normal along -X.
    verts = {
        MakeVert(x0, -half_y, z_min, -1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, pack_tangent),
        MakeVert(x0,  half_y, z_min, -1.f, 0.f, 0.f, 1.f, 0.f, 0.f, 1.f, 0.f, pack_tangent),
        MakeVert(x0,  half_y, z_max, -1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 1.f, 0.f, pack_tangent),
        MakeVert(x0, -half_y, z_max, -1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 1.f, 0.f, pack_tangent),
    };
    idxs = {0u, 1u, 2u, 0u, 2u, 3u};
}

// Unit cube centered at origin with half-extent h.
void BuildBoxMesh(float h, std::vector<GpuVertex>& verts, std::vector<uint32_t>& idxs) {
    struct Face { float n[3]; float p[4][3]; };
    const Face faces[6] = {
        {{-1,0,0}, {{-h,-h,-h},{-h, h,-h},{-h, h, h},{-h,-h, h}}},
        {{ 1,0,0}, {{ h, h,-h},{ h,-h,-h},{ h,-h, h},{ h, h, h}}},
        {{0,-1,0}, {{ h,-h,-h},{-h,-h,-h},{-h,-h, h},{ h,-h, h}}},
        {{0, 1,0}, {{-h, h,-h},{ h, h,-h},{ h, h, h},{-h, h, h}}},
        {{0,0, 1}, {{-h,-h, h},{ h,-h, h},{ h, h, h},{-h, h, h}}},
        {{0,0,-1}, {{-h, h,-h},{ h, h,-h},{ h,-h,-h},{-h,-h,-h}}},
    };
    verts.clear();
    idxs.clear();
    for (int f = 0; f < 6; ++f) {
        const uint32_t base = static_cast<uint32_t>(verts.size());
        verts.push_back(MakeVert(faces[f].p[0][0], faces[f].p[0][1], faces[f].p[0][2], faces[f].n[0], faces[f].n[1], faces[f].n[2], 0.f, 0.f));
        verts.push_back(MakeVert(faces[f].p[1][0], faces[f].p[1][1], faces[f].p[1][2], faces[f].n[0], faces[f].n[1], faces[f].n[2], 1.f, 0.f));
        verts.push_back(MakeVert(faces[f].p[2][0], faces[f].p[2][1], faces[f].p[2][2], faces[f].n[0], faces[f].n[1], faces[f].n[2], 1.f, 1.f));
        verts.push_back(MakeVert(faces[f].p[3][0], faces[f].p[3][1], faces[f].p[3][2], faces[f].n[0], faces[f].n[1], faces[f].n[2], 0.f, 1.f));
        idxs.push_back(base + 0u); idxs.push_back(base + 1u); idxs.push_back(base + 2u);
        idxs.push_back(base + 0u); idxs.push_back(base + 2u); idxs.push_back(base + 3u);
    }
}

GpuFrameConstants MakeTestFrame(const FVector& eye, const FVector& target, int w, int h,
                                const FVector& sun_dir_in, float sun_intensity, float sky_intensity) {
    GpuFrameConstants f{};
    const GpuMat4 view = MakeLookAtMatrixZUp(eye, target, FVector(0.0, 0.0, 1.0));
    const GpuMat4 proj = MakePerspectiveMatrixZUp(55.0f, static_cast<float>(w) / static_cast<float>(h), 5.0f, 10000.0f);
    f.view_proj = MultiplyMat4(proj, view);
    f.inv_view_proj = InvertMat4(f.view_proj);
    f.prev_view_proj = f.view_proj;

    FVector sd = sun_dir_in;
    const double sl = std::sqrt(sd.X * sd.X + sd.Y * sd.Y + sd.Z * sd.Z);
    if (sl > 1e-6) { sd.X /= sl; sd.Y /= sl; sd.Z /= sl; }
    const FVector sun_eye = target + sd * 1200.0;
    const FVector sun_up = (std::fabs(sd.Z) < 0.95) ? FVector(0.0, 0.0, 1.0) : FVector(1.0, 0.0, 0.0);
    const GpuMat4 sview = MakeLookAtMatrixZUp(sun_eye, target, sun_up);
    const float extents[3] = {450.0f, 1600.0f, 5000.0f};
    for (int c = 0; c < 3; ++c) {
        const GpuMat4 sproj = MakeOrthoMatrixZUp(extents[c], 10.0f, 4000.0f);
        f.cascade_view_proj[c] = MultiplyMat4(sproj, sview);
    }
    f.cascade_splits[0] = 600.0f;
    f.cascade_splits[1] = 2400.0f;
    f.cascade_splits[2] = 8000.0f;
    f.cascade_splits[3] = 0.0f;

    f.camera_pos[0] = static_cast<float>(eye.X);
    f.camera_pos[1] = static_cast<float>(eye.Y);
    f.camera_pos[2] = static_cast<float>(eye.Z);
    f.camera_pos[3] = 1.0f;

    f.sun_dir[0] = static_cast<float>(sd.X);
    f.sun_dir[1] = static_cast<float>(sd.Y);
    f.sun_dir[2] = static_cast<float>(sd.Z);
    f.sun_dir[3] = sun_intensity;

    f.sun_color[0] = 1.0f; f.sun_color[1] = 0.96f; f.sun_color[2] = 0.88f;
    f.sun_color[3] = sky_intensity;

    f.sky_color[0] = 0.42f; f.sky_color[1] = 0.62f; f.sky_color[2] = 0.92f;
    f.sky_color[3] = 0.0f;

    f.post_params[0] = 0.0f; // vignette
    f.post_params[1] = 0.0f; // bloom
    f.post_params[2] = 5.0f; // near_clip
    f.post_params[3] = 0.0f;

    f.scene_tint[0] = f.scene_tint[1] = f.scene_tint[2] = f.scene_tint[3] = 1.0f;
    f.shadow_params[0] = 1.0f;
    f.shadow_params[1] = 0.0012f;
    f.shadow_params[2] = 1.0f / 2048.0f;
    f.shadow_params[3] = 450.0f;

    // Enable shadows + GTAO + SkyAtmosphere (disable TAA for single-frame determinism)
    f.jitter_params[0] = 0.0f;
    f.jitter_params[1] = 0.0f;
    f.jitter_params[2] = 0.0f;
    f.jitter_params[3] = static_cast<float>(1u | 2u | 8u | 32u);

    f.pp_grade[1] = 1.0f;
    f.pp_grade[2] = 1.0f;
    f.pp_fade_sss[2] = 1.0f;

    FinalizeFrameCameraRelativeProjection(f);
    return f;
}

double MeanPatchLuma(const std::vector<uint8_t>& rgba, int w, int h, int x0, int y0, int bw, int bh) {
    const int cx0 = std::clamp(x0, 0, w - 1);
    const int cy0 = std::clamp(y0, 0, h - 1);
    const int cx1 = std::clamp(x0 + bw, cx0 + 1, w);
    const int cy1 = std::clamp(y0 + bh, cy0 + 1, h);
    double sum = 0.0;
    int cnt = 0;
    for (int y = cy0; y < cy1; ++y) {
        for (int x = cx0; x < cx1; ++x) {
            const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            sum += 0.2126 * rgba[i + 0] + 0.7152 * rgba[i + 1] + 0.0722 * rgba[i + 2];
            ++cnt;
        }
    }
    return (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.0;
}

void UploadUniformSurfaceCache(IRHIDevice* vk, float sky_occ) {
    std::vector<FVioSHIrradiance> probes(2u * 2u * 2u);
    for (auto& p : probes) {
        p.sh[0][0] = 0.08f * sky_occ;
        p.sh[0][1] = 0.08f * sky_occ;
        p.sh[0][2] = 0.09f * sky_occ;
        p.sh[0][3] = sky_occ;
    }
    CHECK(vk->UploadSurfaceCacheProbes(FVector(-2000.0, -2000.0, -500.0),
                                       FVector(2000.0, 2000.0, 2000.0),
                                       2, 2, 2, probes, 0.85f));
}

} // namespace

// ============================================================================
// Issue #148: Live Vulkan 1.3 Visual Parity Rendering Contracts
// Verifies hardware PCF CSM shadows, lossless packed-tangent normal mapping,
// post-GTAO shadowed volumetric fog (with exact 0.0 dark residual + SurfaceCache
// sky_occ grounding), and clear viewing glass single front-face reflection.
// ============================================================================
OOO_TEST(Issue148_Vulkan13VisualParityContracts) {
    OOO_SKIP_IF_NO_VULKAN_GPU("Issue148_Vulkan13VisualParityContracts");
    auto vk = CreateVulkanRHIDevice();
    CHECK(vk != nullptr);
    const int W = 320, H = 180;
    CHECK(vk->Initialize(W, H, true, nullptr));
    const auto st0 = GetVulkanRuntimeStats(vk.get());
    CHECK(st0.hardware_active);

    // --- Contract A: Hardware PCF CSM Shadow Occlusion (clean contrast, no acne) ---
    {
        const Uuid7 floor_id = Uuid7::New();
        const Uuid7 blocker_id = Uuid7::New();
        std::vector<GpuVertex> fverts, bverts;
        std::vector<uint32_t> fidxs, bidxs;
        BuildFloorQuad(400.0f, 0.0f, false, fverts, fidxs);
        BuildBoxMesh(55.0f, bverts, bidxs);
        CHECK(vk->UploadStaticMesh(floor_id, fverts.data(), static_cast<uint32_t>(fverts.size()),
                                   fidxs.data(), static_cast<uint32_t>(fidxs.size()), 1u));
        CHECK(vk->UploadStaticMesh(blocker_id, bverts.data(), static_cast<uint32_t>(bverts.size()),
                                   bidxs.data(), static_cast<uint32_t>(bidxs.size()), 1u));

        GpuFrameConstants frame = MakeTestFrame(
            FVector(-320.0, 0.0, 260.0), FVector(0.0, 0.0, 0.0), W, H,
            FVector(0.0, 0.15, 0.98), 4.5f, 0.6f);

        RenderDrawItem floor_item{};
        floor_item.mesh_id = floor_id;
        floor_item.vertex_count = static_cast<uint32_t>(fverts.size());
        floor_item.index_count = static_cast<uint32_t>(fidxs.size());
        floor_item.cast_shadow = false;
        floor_item.in_shadow_range = true;
        floor_item.uniforms.model = MakeIdentityMat();
        floor_item.uniforms.base_color[0] = 0.65f;
        floor_item.uniforms.base_color[1] = 0.65f;
        floor_item.uniforms.base_color[2] = 0.65f;
        floor_item.uniforms.base_color[3] = 1.0f;
        floor_item.uniforms.material_params[0] = 0.85f; // matte roughness

        RenderDrawItem blocker_item{};
        blocker_item.mesh_id = blocker_id;
        blocker_item.vertex_count = static_cast<uint32_t>(bverts.size());
        blocker_item.index_count = static_cast<uint32_t>(bidxs.size());
        blocker_item.cast_shadow = true;
        blocker_item.in_shadow_range = true;
        // Hover high overhead so camera looks underneath it directly onto its floor shadow
        FTransform bxf;
        bxf.Translation = FVector(0.0, 20.0, 220.0);
        blocker_item.uniforms.model = MakeModelMatrix(bxf);
        blocker_item.uniforms.base_color[0] = 0.3f;
        blocker_item.uniforms.base_color[1] = 0.3f;
        blocker_item.uniforms.base_color[2] = 0.3f;
        blocker_item.uniforms.base_color[3] = 1.0f;
        blocker_item.uniforms.material_params[0] = 0.8f;

        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        CHECK(vk->RenderFrameAAA(frame, {}, {floor_item, blocker_item}, {}, {}, nullptr));
        CHECK(vk->RenderFrameAAA(frame, {}, {floor_item, blocker_item}, {}, {}, nullptr));
        CHECK(vk->ReadbackColorRGBA8(rgba, rw, rh));
        CHECK_EQ(rw, W);
        CHECK_EQ(rh, H);

        // Shadow lands near center of floor; left/right floor edges are directly sunlit.
        const double shadow_luma = MeanPatchLuma(rgba, W, H, W / 2 - 12, H / 2 - 10, 24, 20);
        const double lit_luma = MeanPatchLuma(rgba, W, H, 28, H / 2 + 12, 32, 24);
        std::printf("  [Issue148 CSM HW-PCF] lit_luma=%.2f  shadow_luma=%.2f  ratio=%.2fx\n",
                    lit_luma, shadow_luma, lit_luma / std::max(shadow_luma, 0.01));
        CHECK(lit_luma > 80.0);
        CHECK(lit_luma > shadow_luma * 1.35);
    }

    // --- Contract B: Lossless Packed-Tangent Normal Map Unpacking (Vertex Attr 5) ---
    {
        const Uuid7 wall_id = Uuid7::New();
        const Uuid7 nmap_id = Uuid7::New();
        std::vector<GpuVertex> wverts;
        std::vector<uint32_t> widxs;
        BuildWallQuad(120.0f, 160.0f, -90.0f, 90.0f, true /* pack_tangent */, wverts, widxs);
        CHECK(vk->UploadStaticMesh(wall_id, wverts.data(), static_cast<uint32_t>(wverts.size()),
                                   widxs.data(), static_cast<uint32_t>(widxs.size()), 1u));

        // 64x64 split tangent-space normal map:
        // Left half (u < 0.5): tangent normal tilted toward +T (+Y, toward side sun)
        // Right half (u >= 0.5): tangent normal tilted toward -T (-Y, away from side sun)
        const int TW = 64, TH = 64;
        std::vector<uint8_t> ntex(static_cast<size_t>(TW * TH) * 4u, 255u);
        for (int y = 0; y < TH; ++y) {
            for (int x = 0; x < TW; ++x) {
                const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(TW) + static_cast<size_t>(x)) * 4u;
                const float nx = (x < TW / 2) ? 0.85f : -0.85f;
                const float nz = std::sqrt(std::max(0.0f, 1.0f - nx * nx));
                ntex[i + 0] = static_cast<uint8_t>(std::clamp(std::lrint((nx * 0.5f + 0.5f) * 255.0f), 0L, 255L));
                ntex[i + 1] = 128u;
                ntex[i + 2] = static_cast<uint8_t>(std::clamp(std::lrint((nz * 0.5f + 0.5f) * 255.0f), 0L, 255L));
                ntex[i + 3] = 255u;
            }
        }
        CHECK(vk->UploadTextureRGBA8Ex(nmap_id, TW, TH, ntex.data(), false /* linear */));

        // Camera looks from -X toward wall at +X; sun comes from (-X, +Y, +Z) so +Y tilt catches strong sun.
        GpuFrameConstants frame = MakeTestFrame(
            FVector(-180.0, 0.0, 0.0), FVector(120.0, 0.0, 0.0), W, H,
            FVector(-0.40, 0.88, 0.25), 5.0f, 0.25f);
        frame.shadow_params[0] = 0.0f;

        RenderDrawItem wall{};
        wall.mesh_id = wall_id;
        wall.normal_texture_id = nmap_id;
        wall.vertex_count = static_cast<uint32_t>(wverts.size());
        wall.index_count = static_cast<uint32_t>(widxs.size());
        wall.cast_shadow = false;
        wall.in_shadow_range = false;
        wall.uniforms.model = MakeIdentityMat();
        wall.uniforms.base_color[0] = 0.55f;
        wall.uniforms.base_color[1] = 0.55f;
        wall.uniforms.base_color[2] = 0.55f;
        wall.uniforms.base_color[3] = 1.0f;
        wall.uniforms.material_params[0] = 0.82f;
        wall.uniforms.material_params[3] = 1.0f; // has_normal_map = 1

        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        CHECK(vk->RenderFrameAAA(frame, {}, {wall}, {}, {}, nullptr));
        CHECK(vk->ReadbackColorRGBA8(rgba, rw, rh));

        // With camera looking +X and up +Z, screen-left is -Y (u < 0.5, tilted +Y toward sun -> BRIGHT)
        // and screen-right is +Y (u >= 0.5, tilted -Y away from sun -> DARK).
        const double half_a = MeanPatchLuma(rgba, W, H, W / 2 - 70, H / 2 - 20, 40, 40);
        const double half_b = MeanPatchLuma(rgba, W, H, W / 2 + 30, H / 2 - 20, 40, 40);
        const double delta = std::fabs(half_a - half_b);
        std::printf("  [Issue148 PackedTangent] left_luma=%.2f  right_luma=%.2f  |delta|=%.2f\n",
                    half_a, half_b, delta);
        CHECK(delta > 25.0);
    }

    // --- Contract C: Post-GTAO Shadowed Volumetric Fog (Exact 0.0 Dark Residual + SurfaceCache Grounding) ---
    {
        const Uuid7 dist_wall_id = Uuid7::New();
        std::vector<GpuVertex> dverts;
        std::vector<uint32_t> didxs;
        BuildWallQuad(1800.0f, 1200.0f, -600.0f, 600.0f, false, dverts, didxs);
        CHECK(vk->UploadStaticMesh(dist_wall_id, dverts.data(), static_cast<uint32_t>(dverts.size()),
                                   didxs.data(), static_cast<uint32_t>(didxs.size()), 1u));

        RenderDrawItem dist_wall{};
        dist_wall.mesh_id = dist_wall_id;
        dist_wall.vertex_count = static_cast<uint32_t>(dverts.size());
        dist_wall.index_count = static_cast<uint32_t>(didxs.size());
        dist_wall.cast_shadow = false;
        dist_wall.in_shadow_range = false;
        dist_wall.uniforms.model = MakeIdentityMat();
        dist_wall.uniforms.base_color[0] = 0.04f;
        dist_wall.uniforms.base_color[1] = 0.04f;
        dist_wall.uniforms.base_color[2] = 0.04f;
        dist_wall.uniforms.base_color[3] = 1.0f;
        dist_wall.uniforms.material_params[0] = 0.9f;

        // 1) Total darkness (sun=0, sky=0) with strong fog params -> MUST have 0.0 residual!
        GpuFrameConstants dark_frame = MakeTestFrame(
            FVector(-200.0, 0.0, 0.0), FVector(1800.0, 0.0, 0.0), W, H,
            FVector(0.3, 0.3, 0.9), 0.0f, 0.0f);
        dark_frame.sky_color[0] = dark_frame.sky_color[1] = dark_frame.sky_color[2] = 0.0f;
        dark_frame.fog_params[0] = 0.004f;
        dark_frame.fog_params[1] = 0.0002f;
        dark_frame.fog_params[2] = 0.85f;
        dark_frame.fog_params[3] = 10.0f;
        dark_frame.fog_color[0] = 0.8f; dark_frame.fog_color[1] = 0.85f; dark_frame.fog_color[2] = 0.95f;
        UploadUniformSurfaceCache(vk.get(), 1.0f);

        std::vector<uint8_t> rgba_dark, rgba_open, rgba_tunnel;
        int rw = 0, rh = 0;
        CHECK(vk->RenderFrameAAA(dark_frame, {}, {dist_wall}, {}, {}, nullptr));
        CHECK(vk->ReadbackColorRGBA8(rgba_dark, rw, rh));
        const double dark_luma = MeanPatchLuma(rgba_dark, W, H, W / 2 - 20, H / 2 - 20, 40, 40);

        // 2) Lit fog in open sky (sky_occ = 1.0) vs covered tunnel (sky_occ = 0.05) with sun off (pure sky airlight)
        GpuFrameConstants lit_fog_frame = MakeTestFrame(
            FVector(-200.0, 0.0, 0.0), FVector(1800.0, 0.0, 0.0), W, H,
            FVector(0.3, 0.3, 0.9), 0.0f, 3.2f);
        lit_fog_frame.fog_params[0] = 0.008f;
        lit_fog_frame.fog_params[1] = 0.0002f;
        lit_fog_frame.fog_params[2] = 0.85f;
        lit_fog_frame.fog_params[3] = 10.0f;
        lit_fog_frame.fog_color[0] = 0.72f; lit_fog_frame.fog_color[1] = 0.82f; lit_fog_frame.fog_color[2] = 0.96f;

        UploadUniformSurfaceCache(vk.get(), 1.0f);
        CHECK(vk->RenderFrameAAA(lit_fog_frame, {}, {dist_wall}, {}, {}, nullptr));
        CHECK(vk->ReadbackColorRGBA8(rgba_open, rw, rh));
        const double open_luma = MeanPatchLuma(rgba_open, W, H, W / 2 - 20, H / 2 - 20, 40, 40);

        UploadUniformSurfaceCache(vk.get(), 0.05f);
        CHECK(vk->RenderFrameAAA(lit_fog_frame, {}, {dist_wall}, {}, {}, nullptr));
        CHECK(vk->ReadbackColorRGBA8(rgba_tunnel, rw, rh));
        const double tunnel_luma = MeanPatchLuma(rgba_tunnel, W, H, W / 2 - 20, H / 2 - 20, 40, 40);

        std::printf("  [Issue148 ShadowedVolFog] dark_residual=%.2f  open_sky_occ1=%.2f  tunnel_sky_occ0.05=%.2f\n",
                    dark_luma, open_luma, tunnel_luma);
        CHECK(dark_luma < 0.5);
        CHECK(open_luma > 18.0);
        CHECK(open_luma > tunnel_luma * 2.0);
    }

    // --- Contract D: Clear Viewing Glass Single Front-Face & Back-Face Discard ---
    {
        const Uuid7 bg_id = Uuid7::New();
        const Uuid7 glass_id = Uuid7::New();
        std::vector<GpuVertex> bverts, gverts;
        std::vector<uint32_t> bidxs, gidxs;
        BuildWallQuad(240.0f, 220.0f, -140.0f, 140.0f, false, bverts, bidxs);
        BuildBoxMesh(55.0f, gverts, gidxs);
        CHECK(vk->UploadStaticMesh(bg_id, bverts.data(), static_cast<uint32_t>(bverts.size()),
                                   bidxs.data(), static_cast<uint32_t>(bidxs.size()), 1u));
        CHECK(vk->UploadStaticMesh(glass_id, gverts.data(), static_cast<uint32_t>(gverts.size()),
                                   gidxs.data(), static_cast<uint32_t>(gidxs.size()), 1u));

        GpuFrameConstants frame = MakeTestFrame(
            FVector(-210.0, -145.0, 25.0), FVector(0.0, 0.0, 0.0), W, H,
            FVector(-0.3, 0.2, 0.93), 1.8f, 2.2f);
        frame.shadow_params[0] = 0.0f;

        RenderDrawItem bg{};
        bg.mesh_id = bg_id;
        bg.vertex_count = static_cast<uint32_t>(bverts.size());
        bg.index_count = static_cast<uint32_t>(bidxs.size());
        bg.uniforms.model = MakeIdentityMat();
        bg.uniforms.base_color[0] = 0.42f; bg.uniforms.base_color[1] = 0.05f; bg.uniforms.base_color[2] = 0.04f; bg.uniforms.base_color[3] = 1.0f;
        bg.uniforms.material_params[0] = 0.90f;

        RenderDrawItem glass{};
        glass.mesh_id = glass_id;
        glass.translucent = true;
        glass.vertex_count = static_cast<uint32_t>(gverts.size());
        glass.index_count = static_cast<uint32_t>(gidxs.size());
        glass.uniforms.model = MakeIdentityMat();
        glass.uniforms.base_color[0] = 0.92f; glass.uniforms.base_color[1] = 0.96f; glass.uniforms.base_color[2] = 1.0f;
        glass.uniforms.base_color[3] = 0.18f; // clear viewing glass opacity < 0.35
        glass.uniforms.material_params[0] = 0.06f; // smooth glass roughness
        glass.uniforms.material_params[2] = 0.5f;

        std::vector<uint8_t> rgba_bg, rgba_glass;
        int rw = 0, rh = 0;
        CHECK(vk->RenderFrameAAA(frame, {}, {bg}, {}, {}, nullptr));
        CHECK(vk->ReadbackColorRGBA8(rgba_bg, rw, rh));
        CHECK(vk->RenderFrameAAA(frame, {}, {bg, glass}, {}, {}, nullptr));
        CHECK(vk->ReadbackColorRGBA8(rgba_glass, rw, rh));

        // Center pixel must transmit the warm red backdrop through clear glass while adding cool Fresnel reflection
        const size_t ci = (static_cast<size_t>(H / 2) * static_cast<size_t>(W) + static_cast<size_t>(W / 2)) * 4u;
        const float r_bg = rgba_bg[ci + 0], b_bg = rgba_bg[ci + 2];
        const float r_gl = rgba_glass[ci + 0], b_gl = rgba_glass[ci + 2];
        std::printf("  [Issue148 ClearGlass] bg=(R=%.0f,B=%.0f)  through_glass=(R=%.0f,B=%.0f)\n",
                    r_bg, b_bg, r_gl, b_gl);
        CHECK(r_gl > r_bg * 0.45f); // Clear transmission preserves red backdrop (not opaque/black)
        CHECK(b_gl > b_bg + 5.0f);  // Specular sky/env reflection adds blue sheen on front face
    }

    vk->Shutdown();
}

// ============================================================================
// Issues #149 & #157 (Vulkan 1.3):
// Verifies 3-slot multi-frame-in-flight pipelining, 0 steady-state descriptor
// set updates via persistent per-slot caches, pipelined hardware GPU timestamps,
// and hazard-free Resize / TAAU / TrimTextureTopMips / SyncReadback / AsyncCapture
// / Shutdown while frames are actively in flight.
// ============================================================================
OOO_TEST(Issue149_Issue157_Vulkan13MultiFramePipeliningAndDescriptorCache) {
    OOO_SKIP_IF_NO_VULKAN_GPU("Issue149_Issue157_Vulkan13MultiFramePipeliningAndDescriptorCache");
    auto vk = CreateVulkanRHIDevice();
    CHECK(vk != nullptr);
    CHECK(vk->Initialize(320, 180, true, nullptr));

    const auto init_stats = GetVulkanRuntimeStats(vk.get());
    CHECK(init_stats.hardware_active);
    CHECK_EQ(init_stats.frames_in_flight_slots, 3u);

    // Upload a static mesh and a 256x256 mipmapped RGBA8 texture for trimming stress later
    const Uuid7 mesh_id = Uuid7::New();
    const Uuid7 tex_id = Uuid7::New();
    std::vector<GpuVertex> verts;
    std::vector<uint32_t> idxs;
    BuildBoxMesh(70.0f, verts, idxs);
    CHECK(vk->UploadStaticMesh(mesh_id, verts.data(), static_cast<uint32_t>(verts.size()),
                               idxs.data(), static_cast<uint32_t>(idxs.size()), 1u));

    const int TW = 256, TH = 256;
    std::vector<uint8_t> tex(static_cast<size_t>(TW * TH) * 4u, 255u);
    for (int y = 0; y < TH; ++y) {
        for (int x = 0; x < TW; ++x) {
            const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(TW) + static_cast<size_t>(x)) * 4u;
            const bool chk = (((x >> 4) ^ (y >> 4)) & 1) != 0;
            tex[i + 0] = chk ? 210u : 80u;
            tex[i + 1] = chk ? 160u : 120u;
            tex[i + 2] = chk ? 110u : 190u;
            tex[i + 3] = 255u;
        }
    }
    CHECK(vk->UploadTextureRGBA8Ex(tex_id, TW, TH, tex.data(), true));
    UploadUniformSurfaceCache(vk.get(), 0.85f);

    RenderDrawItem item{};
    item.mesh_id = mesh_id;
    item.texture_id = tex_id;
    item.vertex_count = static_cast<uint32_t>(verts.size());
    item.index_count = static_cast<uint32_t>(idxs.size());
    item.cast_shadow = true;
    item.in_shadow_range = true;
    item.uniforms.model = MakeIdentityMat();
    item.uniforms.base_color[0] = 0.9f; item.uniforms.base_color[1] = 0.9f;
    item.uniforms.base_color[2] = 0.9f; item.uniforms.base_color[3] = 1.0f;
    item.uniforms.material_params[0] = 0.5f;
    item.uniforms.material_params[2] = 1.0f; // has_albedo_tex

    // 1) Warm up all (3 frame slots x 2 TAA ping-pong history views) after frame 0 bootstrap (= 8 frames),
    //    then run 18 steady-state pipelined frames (frames 8..25) and prove 0 descriptor updates!
    for (int f = 0; f < 8; ++f) {
        GpuFrameConstants frame = MakeTestFrame(
            FVector(-260.0 + f * 1.5, 40.0, 90.0), FVector(0.0, 0.0, 0.0), 320, 180,
            FVector(-0.4, 0.3, 0.85), 4.0f, 1.2f);
        frame.camera_pos[3] = static_cast<float>(f) * (1.0f / 60.0f);
        CHECK(vk->RenderFrameAAA(frame, {}, {item}, {}, {}, nullptr));
    }
    const auto stats_warm = GetVulkanRuntimeStats(vk.get());
    const uint64_t seq_start = vk->SubmittedFrameSequence();

    for (int f = 8; f < 26; ++f) {
        GpuFrameConstants frame = MakeTestFrame(
            FVector(-260.0 + f * 1.5, 40.0, 90.0), FVector(0.0, 0.0, 0.0), 320, 180,
            FVector(-0.4, 0.3, 0.85), 4.0f, 1.2f);
        frame.camera_pos[3] = static_cast<float>(f) * (1.0f / 60.0f);
        CHECK(vk->RenderFrameAAA(frame, {}, {item}, {}, {}, nullptr));
    }
    const auto stats_steady = GetVulkanRuntimeStats(vk.get());
    const uint64_t seq_end = vk->SubmittedFrameSequence();

    const uint32_t steady_desc_updates = stats_steady.descriptor_set_updates - stats_warm.descriptor_set_updates;
    const uint32_t steady_pipelined = stats_steady.pipelined_submissions - stats_warm.pipelined_submissions;
    std::printf("  [Issue149/157 Pipelining] slots=%u  steady_pipelined=%u/18  steady_desc_updates=%u  gpu_ms=%.4f\n",
                stats_steady.frames_in_flight_slots, steady_pipelined, steady_desc_updates, vk->LastFrameGpuMs());

    CHECK_EQ(stats_steady.frames_in_flight_slots, 3u);
    CHECK(steady_pipelined >= 18u);
    CHECK_EQ(steady_desc_updates, 0u);
    CHECK(seq_end >= seq_start + 18u);

    // 2) Verify pipelined hardware GPU timestamps & WaitForGpuPassTimings harvest
    vk->WaitForGpuPassTimings();
    if (vk->AreGpuTimestampCountersEnabled()) {
        const auto sum = vk->LastFrameTimingSummary();
        CHECK_EQ(sum.source, EGpuPassTimingSource::HardwarePassTimestamps);
        CHECK_EQ(sum.coverage, EGpuPassTimingCoverage::Full);
        CHECK(vk->LastFrameGpuMs() >= 0.0 && vk->LastFrameGpuMs() < 5000.0);
        std::vector<double> gpu_hist;
        CHECK(vk->CollectCompletedGpuFrameTimes(seq_start + 1u, seq_end, gpu_hist));
        CHECK_EQ(gpu_hist.size(), static_cast<size_t>(seq_end - seq_start));
        for (double ms : gpu_hist) {
            CHECK(ms >= 0.0 && ms < 5000.0);
        }
    }

    // 3) Edge case: synchronous ReadbackColorRGBA8 right after pipelined burst (must drain cleanly!)
    {
        for (int f = 0; f < 4; ++f) {
            GpuFrameConstants frame = MakeTestFrame(
                FVector(-240.0, 40.0, 90.0), FVector(0.0, 0.0, 0.0), 320, 180,
                FVector(-0.4, 0.3, 0.85), 4.0f, 1.2f);
            CHECK(vk->RenderFrameAAA(frame, {}, {item}, {}, {}, nullptr));
        }
        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        CHECK(vk->ReadbackColorRGBA8(rgba, rw, rh));
        CHECK_EQ(rw, 320);
        CHECK_EQ(rh, 180);
        CHECK(MeanPatchLuma(rgba, rw, rh, 120, 60, 80, 60) > 10.0);
    }

    // 4) Edge case: Async staging-ring captures interleaved with 3-slot pipelining (Issue #155 + #149)
    if (vk->SupportsAsyncFrameCapture()) {
        constexpr uint32_t kNumAsync = 6u;
        constexpr uint32_t kRingSlots = 4u;
        std::vector<uint64_t> pending;
        for (uint32_t k = 0; k < kNumAsync; ++k) {
            // Keep ring bounded (<= kRingSlots active)
            if (pending.size() >= kRingSlots) {
                GpuAsyncCaptureReadback out{};
                CHECK(vk->ResolveAsyncFrameCapture(pending.front(), true, out));
                CHECK_EQ(out.width, 320);
                CHECK_EQ(out.height, 180);
                CHECK_EQ(out.rgba8.size(), static_cast<size_t>(320 * 180 * 4));
                pending.erase(pending.begin());
            }
            const uint64_t handle = 7000u + k;
            CHECK(vk->ArmAsyncFrameCapture(handle, k + 1u, k + 1u, kRingSlots));
            GpuFrameConstants frame = MakeTestFrame(
                FVector(-250.0 + k * 3.0, 40.0, 90.0), FVector(0.0, 0.0, 0.0), 320, 180,
                FVector(-0.4, 0.3, 0.85), 4.0f, 1.2f);
            CHECK(vk->RenderFrameAAA(frame, {}, {item}, {}, {}, nullptr));
            pending.push_back(handle);
        }
        for (uint64_t h : pending) {
            GpuAsyncCaptureReadback out{};
            CHECK(vk->ResolveAsyncFrameCapture(h, true, out));
            CHECK_EQ(out.width, 320);
            CHECK_EQ(out.height, 180);
            CHECK_EQ(out.rgba8.size(), static_cast<size_t>(320 * 180 * 4));
            CHECK(MeanPatchLuma(out.rgba8, out.width, out.height, 120, 60, 80, 60) > 10.0);
        }
    }

    // 5) Edge case: TrimTextureTopMips while 3 frames are actively in flight (must drain + invalidate desc cache!)
    {
        for (int f = 0; f < 4; ++f) {
            GpuFrameConstants frame = MakeTestFrame(
                FVector(-240.0, 40.0, 90.0), FVector(0.0, 0.0, 0.0), 320, 180,
                FVector(-0.4, 0.3, 0.85), 4.0f, 1.2f);
            CHECK(vk->RenderFrameAAA(frame, {}, {item}, {}, {}, nullptr));
        }
        uint64_t new_bytes = 0u;
        CHECK(vk->TrimTextureTopMips(tex_id, 2u, &new_bytes));
        CHECK(new_bytes > 0u);
        for (int f = 0; f < 4; ++f) {
            GpuFrameConstants frame = MakeTestFrame(
                FVector(-240.0, 40.0, 90.0), FVector(0.0, 0.0, 0.0), 320, 180,
                FVector(-0.4, 0.3, 0.85), 4.0f, 1.2f);
            CHECK(vk->RenderFrameAAA(frame, {}, {item}, {}, {}, nullptr));
        }
        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        CHECK(vk->ReadbackColorRGBA8(rgba, rw, rh));
        CHECK(MeanPatchLuma(rgba, rw, rh, 120, 60, 80, 60) > 10.0);
    }

    // 6) Edge case: Resize + SetRenderScale (TAAU) while frames are actively in flight
    {
        for (int f = 0; f < 3; ++f) {
            GpuFrameConstants frame = MakeTestFrame(
                FVector(-240.0, 40.0, 90.0), FVector(0.0, 0.0, 0.0), 320, 180,
                FVector(-0.4, 0.3, 0.85), 4.0f, 1.2f);
            CHECK(vk->RenderFrameAAA(frame, {}, {item}, {}, {}, nullptr));
        }
        vk->Resize(480, 270);
        for (int f = 0; f < 5; ++f) {
            GpuFrameConstants frame = MakeTestFrame(
                FVector(-240.0 + f * 2.0, 40.0, 90.0), FVector(0.0, 0.0, 0.0), 480, 270,
                FVector(-0.4, 0.3, 0.85), 4.0f, 1.2f);
            CHECK(vk->RenderFrameAAA(frame, {}, {item}, {}, {}, nullptr));
        }
        vk->SetRenderScale(0.75f);
        for (int f = 0; f < 5; ++f) {
            GpuFrameConstants frame = MakeTestFrame(
                FVector(-240.0 + f * 2.0, 40.0, 90.0), FVector(0.0, 0.0, 0.0), 480, 270,
                FVector(-0.4, 0.3, 0.85), 4.0f, 1.2f);
            CHECK(vk->RenderFrameAAA(frame, {}, {item}, {}, {}, nullptr));
        }
        std::vector<uint8_t> rgba;
        int rw = 0, rh = 0;
        CHECK(vk->ReadbackColorRGBA8(rgba, rw, rh));
        CHECK_EQ(rw, 480);
        CHECK_EQ(rh, 270);
        CHECK(MeanPatchLuma(rgba, rw, rh, 180, 90, 120, 90) > 10.0);
    }

    // 7) Edge case: Empty draws + Shutdown() directly while 3 pipelined frames are in flight!
    {
        vk->SetRenderScale(1.0f);
        for (int f = 0; f < 3; ++f) {
            GpuFrameConstants frame = MakeTestFrame(
                FVector(-240.0, 40.0, 90.0), FVector(0.0, 0.0, 0.0), 480, 270,
                FVector(-0.4, 0.3, 0.85), 4.0f, 1.2f);
            CHECK(vk->RenderFrameAAA(frame, {}, {}, {}, {}, nullptr));
        }
    }

    vk->Shutdown();
}

// ============================================================================
// Issues #148/#149/#157 Stress & Edge-Case Audit:
// 1) ReadbackColorRGBA8 -> ReadbackActorPickIds camera-matrix consistency after
//    pipelined frames (guards against stale slot-0 frame_ubo_ in on-demand pass).
// 2) Standalone compute dispatches (Particles, Ocean, Fluid3D reset, Skin) right
//    after pipelined bursts under Khronos Validation (guards against resetting
//    in-flight compute_desc_pool_ or destroying in-flight fluid_vol_3d_).
// 3) Custom compiled GLSL material (sampler2DArray u_shadow_csm) + Decals +
//    standard PBR (sampler2DArrayShadow) coexisting cleanly with shadows.
// 4) Dynamic moving clustered lights across pipelined frames + >512 GPU timing
//    history retention in CollectCompletedGpuFrameTimes.
// ============================================================================
OOO_TEST(Issue149_Vulkan13PipelinedEdgeCaseHazardsAndPickConsistency) {
    OOO_SKIP_IF_NO_VULKAN_GPU("Issue149_Vulkan13PipelinedEdgeCaseHazardsAndPickConsistency");
    auto vk = CreateVulkanRHIDevice();
    CHECK(vk != nullptr);
    const int W = 320, H = 180;
    CHECK(vk->Initialize(W, H, true, nullptr));

    const Uuid7 box_id = Uuid7::New();
    const Uuid7 floor_id = Uuid7::New();
    std::vector<GpuVertex> bverts, fverts;
    std::vector<uint32_t> bidxs, fidxs;
    BuildBoxMesh(65.0f, bverts, bidxs);
    BuildFloorQuad(400.0f, -70.0f, false, fverts, fidxs);
    CHECK(vk->UploadStaticMesh(box_id, bverts.data(), static_cast<uint32_t>(bverts.size()),
                               bidxs.data(), static_cast<uint32_t>(bidxs.size()), 1u));
    CHECK(vk->UploadStaticMesh(floor_id, fverts.data(), static_cast<uint32_t>(fverts.size()),
                               fidxs.data(), static_cast<uint32_t>(fidxs.size()), 1u));

    RenderDrawItem box_item{};
    box_item.mesh_id = box_id;
    box_item.vertex_count = static_cast<uint32_t>(bverts.size());
    box_item.index_count = static_cast<uint32_t>(bidxs.size());
    box_item.cast_shadow = true;
    box_item.in_shadow_range = true;
    box_item.actor_pick_id = 42u;
    box_item.uniforms.model = MakeIdentityMat();
    box_item.uniforms.base_color[0] = 0.7f; box_item.uniforms.base_color[1] = 0.3f;
    box_item.uniforms.base_color[2] = 0.2f; box_item.uniforms.base_color[3] = 1.0f;
    box_item.uniforms.material_params[0] = 0.6f;

    // 1) Standalone compute dispatches & Fluid3D reset IMMEDIATELY after pipelined bursts
    //    (must drain in-flight slots BEFORE resetting compute_desc_pool_ or destroying fluid_vol_3d_!)
    {
        GpuClusteredLight cl{};
        cl.pos_radius[0] = -80.0f; cl.pos_radius[1] = 0.0f; cl.pos_radius[2] = 90.0f; cl.pos_radius[3] = 500.0f;
        cl.color_inten[0] = 1.0f; cl.color_inten[1] = 0.85f; cl.color_inten[2] = 0.6f; cl.color_inten[3] = 2000.0f;
        CHECK(vk->UploadClusteredLights({cl}));

        auto burst = [&](int n) {
            for (int f = 0; f < n; ++f) {
                GpuFrameConstants frame = MakeTestFrame(
                    FVector(-260.0 + f * 2.0, 20.0, 60.0), FVector(0.0, 0.0, 0.0), W, H,
                    FVector(-0.3, 0.3, 0.9), 4.0f, 1.0f);
                CHECK(vk->RenderFrameAAA(frame, {}, {box_item}, {}, {}, nullptr));
            }
        };

        burst(5);
        GpuParticleSimParams pp{};
        pp.count = 64u; pp.gravity_dt[2] = -980.0f; pp.gravity_dt[3] = 1.0f / 60.0f;
        std::vector<GpuParticleState> parts(64u);
        for (uint32_t i = 0; i < 64u; ++i) {
            parts[i].pos_age[0] = static_cast<float>(i);
            parts[i].pos_age[3] = 0.1f;
            parts[i].vel_life[3] = 2.0f;
        }
        CHECK(vk->SimulateGpuParticles(pp, parts));

        burst(4);
        GpuOceanComputeParams op{};
        op.grid_size = 16u; op.patch_size_cm = 1000.0f; op.time_s = 0.5f; op.wind_speed_mps = 8.0f;
        std::vector<float> ocean_out;
        CHECK(vk->StepOceanWaveComputeGpu(op, ocean_out));
        CHECK_EQ(ocean_out.size(), static_cast<size_t>(16u * 16u * 4u));

        // Fluid 3D active during pipelined frames, then reset=true mid-flight (destroys & recreates fluid_vol_3d_)!
        GpuFluidStepParams fs{};
        fs.dims[0] = 16u; fs.dims[1] = 16u; fs.dims[2] = 16u; fs.dims[3] = 4u;
        GpuFluidVolumeUniforms fu{};
        fu.bounds_min[0] = -150.f; fu.bounds_min[1] = -150.f; fu.bounds_min[2] = -70.f; fu.bounds_min[3] = 1.0f;
        fu.bounds_max[0] =  150.f; fu.bounds_max[1] =  150.f; fu.bounds_max[2] = 150.f; fu.bounds_max[3] = 2.0f;
        CHECK(vk->StepFluidSim3DGpu(fs, fu, true));
        burst(4);
        CHECK(vk->StepFluidSim3DGpu(fs, fu, true));
        burst(4);
        // Disable fluid volume afterward
        fu.bounds_min[3] = 0.0f;
        CHECK(vk->UploadFluidVolume3D(0, 0, 0, nullptr, fu));
    }

    // 2) Stale frame_ubo_ check on large-scene on-demand Pick pass (>64 draws so inline pick is skipped):
    //    render 6 and 7 pipelined frames where prior frames look AWAY from box at origin and the final
    //    frame (guaranteed non-slot-0 in at least one run) looks DIRECTLY at box (actor_pick_id=42),
    //    then ReadbackColorRGBA8() (which switches active slot to 0) followed by ReadbackActorPickIds()!
    std::vector<RenderDrawItem> many_draws;
    many_draws.reserve(66u);
    many_draws.push_back(box_item);
    for (int k = 0; k < 65; ++k) {
        RenderDrawItem bg_item = box_item;
        bg_item.actor_pick_id = 100u + static_cast<uint32_t>(k);
        FTransform xf;
        xf.Translation = FVector(600.0 + k * 20.0, 2000.0, 0.0);
        bg_item.uniforms.model = MakeModelMatrix(xf);
        many_draws.push_back(bg_item);
    }
    for (int n_frames : {6, 7}) {
        for (int f = 0; f < n_frames; ++f) {
            const FVector target = (f + 1 < n_frames) ? FVector(0.0, 2000.0, 0.0) : FVector(0.0, 0.0, 0.0);
            GpuFrameConstants frame = MakeTestFrame(
                FVector(-260.0, 0.0, 40.0), target, W, H,
                FVector(-0.3, 0.3, 0.9), 4.0f, 1.0f);
            CHECK(vk->RenderFrameAAA(frame, {}, many_draws, {}, {}, nullptr));
        }
        std::vector<uint8_t> rgba_pick;
        int cw = 0, ch = 0;
        CHECK(vk->ReadbackColorRGBA8(rgba_pick, cw, ch));
        std::vector<uint32_t> picks;
        int pw = 0, ph = 0;
        CHECK(vk->ReadbackActorPickIds(picks, pw, ph));
        CHECK_EQ(pw, W);
        CHECK_EQ(ph, H);
        const uint32_t center_pick = picks[static_cast<size_t>(H / 2) * static_cast<size_t>(W) + static_cast<size_t>(W / 2)];
        std::printf("  [Issue149 OnDemandPickAfterReadback n=%d] center_pick=%u (expected 42)\n", n_frames, center_pick);
        CHECK_EQ(center_pick, 42u);
    }
    // Also verify ReadbackGBufferContactSheetRGBA8 refreshes color cleanly directly after a pipelined frame (no prior ReadbackColorRGBA8!)
    {
        GpuFrameConstants frame = MakeTestFrame(
            FVector(-260.0, 0.0, 40.0), FVector(0.0, 0.0, 0.0), W, H,
            FVector(-0.3, 0.3, 0.9), 4.0f, 1.0f);
        CHECK(vk->RenderFrameAAA(frame, {}, {box_item}, {}, {}, nullptr));
        std::vector<uint8_t> sheet;
        int sw = 0, sh = 0;
        CHECK(vk->ReadbackGBufferContactSheetRGBA8(sheet, sw, sh));
        CHECK_EQ(sw, W);
        CHECK_EQ(sh, H);
        CHECK(MeanPatchLuma(sheet, sw, sh, 0, 0, W / 2, H / 2) > 5.0);
    }

    // 3) Custom compiled GLSL material (uses sampler2DArray u_shadow_csm) + Decals + standard PBR
    {
        UMaterialGraph mg;
        mg.graph_id = Uuid7::New();
        FMaterialExprNode c1; c1.kind = EMaterialExprKind::Constant3;
        c1.vec3_value[0] = 0.72f; c1.vec3_value[1] = 0.62f; c1.vec3_value[2] = 0.25f;
        FMaterialExprNode r1; r1.kind = EMaterialExprKind::Constant; r1.scalar_value = 0.45f;
        mg.BaseColor = mg.AddNode(c1);
        mg.Roughness = mg.AddNode(r1);
        FCompiledMaterialShader glsl_mat = CompileMaterialGraphFullPbrGlsl(mg);
        CHECK(glsl_mat.ok);
        const Uuid7 custom_id = Uuid7::New();
        CHECK(vk->CompileCustomMaterialShader(custom_id, glsl_mat.source, false));

        RenderDrawItem custom_floor{};
        custom_floor.mesh_id = floor_id;
        custom_floor.custom_shader_id = custom_id;
        custom_floor.vertex_count = static_cast<uint32_t>(fverts.size());
        custom_floor.index_count = static_cast<uint32_t>(fidxs.size());
        custom_floor.cast_shadow = false;
        custom_floor.in_shadow_range = true;
        custom_floor.uniforms.model = MakeIdentityMat();
        custom_floor.uniforms.base_color[0] = 1.f; custom_floor.uniforms.base_color[1] = 1.f;
        custom_floor.uniforms.base_color[2] = 1.f; custom_floor.uniforms.base_color[3] = 1.f;
        custom_floor.uniforms.material_params[0] = 0.5f;

        GpuDecalItem dec{};
        dec.model = MakeIdentityMat();
        dec.uniforms.inv_model = MakeIdentityMat();
        dec.uniforms.color_tint[0] = 0.2f; dec.uniforms.color_tint[1] = 0.8f;
        dec.uniforms.color_tint[2] = 0.3f; dec.uniforms.color_tint[3] = 0.7f;

        GpuFrameConstants frame = MakeTestFrame(
            FVector(-300.0, 0.0, 220.0), FVector(0.0, 0.0, -40.0), W, H,
            FVector(0.1, 0.2, 0.97), 4.5f, 0.8f);
        CHECK(vk->RenderFrameAAA(frame, {}, {custom_floor, box_item}, {dec}, {}, nullptr));
        CHECK(vk->RenderFrameAAA(frame, {}, {custom_floor, box_item}, {dec}, {}, nullptr));
        std::vector<uint8_t> rgba_c;
        int rw = 0, rh = 0;
        CHECK(vk->ReadbackColorRGBA8(rgba_c, rw, rh));
        CHECK(MeanPatchLuma(rgba_c, rw, rh, 20, H / 2, 40, 40) > 25.0);
    }

    // 4) Dynamic moving clustered lights stay pipelined (0 stalls) + >512 GPU timing retention
    {
        constexpr int kManyFrames = 560;
        const uint64_t seq0 = vk->SubmittedFrameSequence();
        const auto st_before = GetVulkanRuntimeStats(vk.get());
        for (int f = 0; f < kManyFrames; ++f) {
            GpuClusteredLight cl{};
            cl.pos_radius[0] = -60.0f + std::sin(static_cast<float>(f) * 0.1f) * 30.0f;
            cl.pos_radius[1] = std::cos(static_cast<float>(f) * 0.1f) * 30.0f;
            cl.pos_radius[2] = 95.0f;
            cl.pos_radius[3] = 450.0f;
            cl.color_inten[0] = 1.0f; cl.color_inten[1] = 0.8f; cl.color_inten[2] = 0.5f; cl.color_inten[3] = 1800.0f;
            CHECK(vk->UploadClusteredLights({cl}));
            GpuFrameConstants frame = MakeTestFrame(
                FVector(-260.0, 0.0, 60.0), FVector(0.0, 0.0, 0.0), W, H,
                FVector(-0.3, 0.3, 0.9), 4.0f, 1.0f);
            CHECK(vk->RenderFrameAAA(frame, {}, {box_item}, {}, {}, nullptr));
        }
        const uint64_t seq1 = vk->SubmittedFrameSequence();
        const auto st_after = GetVulkanRuntimeStats(vk.get());
        CHECK(st_after.pipelined_submissions >= st_before.pipelined_submissions + static_cast<uint32_t>(kManyFrames));
        if (vk->AreGpuTimestampCountersEnabled()) {
            std::vector<double> gts;
            CHECK(vk->CollectCompletedGpuFrameTimes(seq0 + 1u, seq1, gts));
            std::printf("  [Issue149/157 >512GpuHist] collected=%zu / %d\n", gts.size(), kManyFrames);
            CHECK_EQ(gts.size(), static_cast<size_t>(kManyFrames));
        }
    }

    vk->Shutdown();
}
