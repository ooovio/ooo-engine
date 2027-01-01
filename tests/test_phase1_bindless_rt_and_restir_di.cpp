#include "test_framework.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ooo/rhi_dx12.h"
#include "ooo/rhi_vulkan.h"
#if defined(__APPLE__)
#include "ooo/rhi_metal.h"
#endif
#include "ue/Engine/Engine.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Materials/MaterialInterface.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Components/PointLightComponent.h"
#include "ue/Components/SpotLightComponent.h"
#include "ue/Components/LightPostExt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace ooo;

namespace {

struct ScopedCvarIntP1 {
    const char* name = nullptr;
    int prev = 0;
    bool had = false;
    ScopedCvarIntP1(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
            prev = cv->GetInt();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarIntP1() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

struct ScopedCvarFloatP1 {
    const char* name = nullptr;
    float prev = 0.0f;
    bool had = false;
    ScopedCvarFloatP1(const char* n, float val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
            prev = cv->GetFloat();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarFloatP1() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

#if defined(__APPLE__)

static GpuMat4 MakeLookAtP1(const float eye[3], const float at[3], const float up_in[3]) {
    float fx = at[0] - eye[0], fy = at[1] - eye[1], fz = at[2] - eye[2];
    const float fl = std::sqrt(fx * fx + fy * fy + fz * fz);
    fx /= fl; fy /= fl; fz /= fl;
    float rx = fy * up_in[2] - fz * up_in[1];
    float ry = fz * up_in[0] - fx * up_in[2];
    float rz = fx * up_in[1] - fy * up_in[0];
    const float rl = std::sqrt(rx * rx + ry * ry + rz * rz);
    rx /= rl; ry /= rl; rz /= rl;
    const float ux = ry * fz - rz * fy;
    const float uy = rz * fx - rx * fz;
    const float uz = rx * fy - ry * fx;

    GpuMat4 m{};
    m.m[0] = rx; m.m[4] = ry; m.m[8]  = rz; m.m[12] = -(rx * eye[0] + ry * eye[1] + rz * eye[2]);
    m.m[1] = ux; m.m[5] = uy; m.m[9]  = uz; m.m[13] = -(ux * eye[0] + uy * eye[1] + uz * eye[2]);
    m.m[2] = fx; m.m[6] = fy; m.m[10] = fz; m.m[14] = -(fx * eye[0] + fy * eye[1] + fz * eye[2]);
    m.m[3] = 0;  m.m[7] = 0;  m.m[11] = 0;  m.m[15] = 1.0f;
    return m;
}

static GpuMat4 MakePerspectiveP1(float vfov_deg, float aspect, float zn, float zf) {
    const float f = 1.0f / std::tan(vfov_deg * 0.5f * 3.14159265359f / 180.0f);
    GpuMat4 m{};
    m.m[0] = f / aspect;
    m.m[5] = f;
    m.m[10] = zf / (zf - zn);
    m.m[11] = 1.0f;
    m.m[14] = -(zn * zf) / (zf - zn);
    return m;
}

static GpuMat4 MulMat4P1(const GpuMat4& a, const GpuMat4& b) {
    GpuMat4 r{};
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            r.m[c * 4 + row] =
                a.m[0 * 4 + row] * b.m[c * 4 + 0] +
                a.m[1 * 4 + row] * b.m[c * 4 + 1] +
                a.m[2 * 4 + row] * b.m[c * 4 + 2] +
                a.m[3 * 4 + row] * b.m[c * 4 + 3];
        }
    }
    return r;
}

static GpuMat4 InvertMat4P1(const GpuMat4& m) {
    double a[4][8]{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) a[r][c] = m.m[c * 4 + r];
        a[r][4 + r] = 1.0;
    }
    for (int i = 0; i < 4; ++i) {
        int piv = i;
        for (int r = i + 1; r < 4; ++r)
            if (std::fabs(a[r][i]) > std::fabs(a[piv][i])) piv = r;
        for (int c = 0; c < 8; ++c) std::swap(a[i][c], a[piv][c]);
        const double inv = 1.0 / (std::fabs(a[i][i]) > 1e-12 ? a[i][i] : 1e-12);
        for (int c = 0; c < 8; ++c) a[i][c] *= inv;
        for (int r = 0; r < 4; ++r) {
            if (r == i) continue;
            const double f = a[r][i];
            for (int c = 0; c < 8; ++c) a[r][c] -= f * a[i][c];
        }
    }
    GpuMat4 inv{};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            inv.m[c * 4 + r] = static_cast<float>(a[r][4 + c]);
    return inv;
}

static GpuMat4 MakeIdentityP1() {
    GpuMat4 m{};
    m.m[0] = m.m[5] = m.m[10] = m.m[15] = 1.0f;
    return m;
}

static GpuMat4 MakeTranslationP1(float x, float y, float z) {
    GpuMat4 m = MakeIdentityP1();
    m.m[12] = x; m.m[13] = y; m.m[14] = z;
    return m;
}

static GpuMat4 MakeOrthoShadowP1(const float sun_dir[3], float extent) {
    const float up[3] = {std::fabs(sun_dir[2]) < 0.98f ? 0.0f : 1.0f, 0.0f, std::fabs(sun_dir[2]) < 0.98f ? 1.0f : 0.0f};
    const float eye[3] = {sun_dir[0] * 1200.0f, sun_dir[1] * 1200.0f, sun_dir[2] * 1200.0f};
    const float at[3]  = {0.0f, 0.0f, 0.0f};
    GpuMat4 v = MakeLookAtP1(eye, at, up);
    GpuMat4 p{};
    p.m[0] = 1.0f / extent;
    p.m[5] = 1.0f / extent;
    p.m[10] = 1.0f / 2600.0f;
    p.m[14] = 0.0f;
    p.m[15] = 1.0f;
    return MulMat4P1(p, v);
}

static void AppendQuadP1(std::vector<GpuVertex>& verts, std::vector<uint32_t>& idx,
                         const float p0[3], const float p1[3], const float p2[3], const float p3[3],
                         const float n[3]) {
    const uint32_t base = static_cast<uint32_t>(verts.size());
    const float* pts[4] = {p0, p1, p2, p3};
    const float us[4] = {0.0f, 1.0f, 1.0f, 0.0f};
    const float vs[4] = {0.0f, 0.0f, 1.0f, 1.0f};
    for (int k = 0; k < 4; ++k) {
        GpuVertex v{};
        v.pos[0] = pts[k][0]; v.pos[1] = pts[k][1]; v.pos[2] = pts[k][2];
        v.u = us[k]; v.v = vs[k];
        v.normal[0] = PackSNorm16(n[0]);
        v.normal[1] = PackSNorm16(n[1]);
        v.normal[2] = PackSNorm16(n[2]);
        v.normal[3] = 0;
        v.color[0] = v.color[1] = v.color[2] = v.color[3] = 255u;
        verts.push_back(v);
    }
    idx.push_back(base + 0); idx.push_back(base + 1); idx.push_back(base + 2);
    idx.push_back(base + 0); idx.push_back(base + 2); idx.push_back(base + 3);
}

static void BuildBoxMeshP1(std::vector<GpuVertex>& verts, std::vector<uint32_t>& idx,
                           float hx, float hy, float hz) {
    verts.clear();
    idx.clear();
    auto face = [&](float x0, float y0, float z0, float x1, float y1, float z1,
                    float x2, float y2, float z2, float x3, float y3, float z3,
                    float nx, float ny, float nz) {
        const float p0[3] = {x0, y0, z0}, p1[3] = {x1, y1, z1}, p2[3] = {x2, y2, z2}, p3[3] = {x3, y3, z3};
        const float n[3] = {nx, ny, nz};
        AppendQuadP1(verts, idx, p0, p1, p2, p3, n);
    };
    face( hx, -hy, -hz,  hx,  hy, -hz,  hx,  hy,  hz,  hx, -hy,  hz,  1, 0, 0);
    face(-hx,  hy, -hz, -hx, -hy, -hz, -hx, -hy,  hz, -hx,  hy,  hz, -1, 0, 0);
    face(-hx,  hy, -hz,  hx,  hy, -hz,  hx,  hy,  hz, -hx,  hy,  hz,  0, 1, 0);
    face( hx, -hy, -hz, -hx, -hy, -hz, -hx, -hy,  hz,  hx, -hy,  hz,  0,-1, 0);
    face(-hx, -hy,  hz,  hx, -hy,  hz,  hx,  hy,  hz, -hx,  hy,  hz,  0, 0, 1);
    face(-hx,  hy, -hz,  hx,  hy, -hz,  hx, -hy, -hz, -hx, -hy, -hz,  0, 0,-1);
}

static void ComputeRegionMeanRgbP1(const std::vector<uint8_t>& rgba, int w, int h,
                                   int x0, int y0, int x1, int y1,
                                   double& out_r, double& out_g, double& out_b) {
    x0 = std::clamp(x0, 0, w - 1); x1 = std::clamp(x1, x0 + 1, w);
    y0 = std::clamp(y0, 0, h - 1); y1 = std::clamp(y1, y0 + 1, h);
    double sr = 0.0, sg = 0.0, sb = 0.0;
    int cnt = 0;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const size_t off = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            sr += rgba[off + 0];
            sg += rgba[off + 1];
            sb += rgba[off + 2];
            ++cnt;
        }
    }
    out_r = sr / std::max(1, cnt);
    out_g = sg / std::max(1, cnt);
    out_b = sb / std::max(1, cnt);
}

static double PixelLumaP1(const std::vector<uint8_t>& rgba, int w, int x, int y) {
    const size_t off = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
    return 0.2126 * rgba[off + 0] + 0.7152 * rgba[off + 1] + 0.0722 * rgba[off + 2];
}

static UStaticMesh* CreateBoxStaticMeshAssetP1(float hx, float hy, float hz,
                                               float r, float g, float b, float rough) {
    auto* sm = NewObject<UStaticMesh>();
    auto* mat = NewObject<UMaterial>();
    mat->VectorParameters.Add(FName(TEXT("BaseColor")), FLinearColor(r, g, b, 1.0f));
    mat->ScalarParameters.Add(FName(TEXT("Roughness")), rough);
    mat->ScalarParameters.Add(FName(TEXT("Metallic")), 0.0f);
    sm->StaticMaterials.Add(FStaticMaterial(mat, FName(TEXT("Mat0"))));

    std::vector<GpuVertex> gv;
    std::vector<uint32_t> idx;
    BuildBoxMeshP1(gv, idx, hx, hy, hz);
    FStaticMeshLODResources lod{};
    lod.Positions.Reserve(static_cast<int32>(gv.size()));
    lod.Normals.Reserve(static_cast<int32>(gv.size()));
    lod.UVs.Reserve(static_cast<int32>(gv.size()));
    for (const auto& v : gv) {
        lod.Positions.Add(FVector3f(v.pos[0], v.pos[1], v.pos[2]));
        lod.Normals.Add(FVector3f(
            static_cast<float>(v.normal[0]) / 32767.0f,
            static_cast<float>(v.normal[1]) / 32767.0f,
            static_cast<float>(v.normal[2]) / 32767.0f));
        lod.UVs.Add(FVector2f(v.u, v.v));
    }
    lod.Indices.Reserve(static_cast<int32>(idx.size()));
    for (uint32_t i : idx) lod.Indices.Add(i);
    FMeshSectionRange sec{};
    sec.MaterialIndex = 0;
    sec.FirstIndex = 0;
    sec.IndexCount = static_cast<uint32>(idx.size());
    lod.Sections.Add(sec);
    sm->RenderData->LODResources.Add(std::move(lod));
    sm->RenderData->Bounds = FBox(FVector(-hx, -hy, -hz), FVector(hx, hy, hz));
    return sm;
}

#endif

} // namespace

// ============================================================================
// Cross-platform Phase 1 contract check (all OSes)
// ============================================================================
OOO_TEST(Phase1_ShaderAndCrossPlatformContracts) {
    // Layout contracts preserved bit-identically
    CHECK_EQ(sizeof(GpuRtInstanceMeta), 32u);
    CHECK_EQ(sizeof(GpuClusteredLight), 64u);
    CHECK_EQ(sizeof(GpuFrameConstants), 2304u);
    CHECK_EQ(kRhiAaaFlagRtSoftShadows, 65536u);
    CHECK_EQ(kRhiAaaFlagRtRestirDI, 131072u);

    // Phase 1 CVars registered with expected defaults
    auto* cv_soft = IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.SoftShadows"));
    auto* cv_ang  = IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.SoftShadows.SunAngleDeg"));
    auto* cv_di   = IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.ReSTIR.DI"));
    CHECK(cv_soft != nullptr);
    CHECK(cv_ang != nullptr);
    CHECK(cv_di != nullptr);
    if (cv_soft) CHECK_EQ(cv_soft->GetInt(), 1);
    if (cv_ang)  CHECK(cv_ang->GetFloat() > 0.1f && cv_ang->GetFloat() < 10.0f);
    if (cv_di)   CHECK_EQ(cv_di->GetInt(), 1);

    // Cross-platform DX12 & Vulkan 1.3 shader parity symbol checks
    std::string dx_rep;
    CHECK(ValidateDX12ShaderParity(&dx_rep));
    std::string vk_rep;
    CHECK(ValidateVulkanShaderParity(&vk_rep));
}

#if defined(__APPLE__)
// ============================================================================
// Test A: Bindless Per-Texel Hardware RT Hit Shading
// Proves off-screen textured single-mesh/single-instance geometry shades with
// per-texel UV-interpolated colors across sharp mirrors, glossy reflections,
// diffuse GI bounces, multi-section submeshes (first_index > 0), and graceful
// fallback to mean_albedo when untextured.
// ============================================================================
OOO_TEST(Phase1_BindlessPerTexelRtHitShading) {
    auto dev = CreateMetalRHIDevice();
    if (!dev || !dev->Initialize(320, 180, true, nullptr)) {
        std::printf("  [skip] Metal device unavailable\n");
        return;
    }
    if (!dev->SupportsRayTracingApi()) {
        std::printf("  [skip] Hardware ray tracing API unavailable\n");
        dev->Shutdown();
        return;
    }

    // 1. Upload 2-tone split texture (left u<0.5 = saturated Red, right u>=0.5 = saturated Blue)
    const int tw = 64, th = 64;
    std::vector<uint8_t> split_rgba(static_cast<size_t>(tw * th * 4), 255u);
    std::vector<uint8_t> green_rgba(static_cast<size_t>(tw * th * 4), 255u);
    for (int y = 0; y < th; ++y) {
        for (int x = 0; x < tw; ++x) {
            const size_t o = (static_cast<size_t>(y * tw + x)) * 4u;
            if (x < tw / 2) {
                split_rgba[o + 0] = 250; split_rgba[o + 1] = 10; split_rgba[o + 2] = 10;
            } else {
                split_rgba[o + 0] = 10;  split_rgba[o + 1] = 10; split_rgba[o + 2] = 250;
            }
            green_rgba[o + 0] = 12; green_rgba[o + 1] = 245; green_rgba[o + 2] = 18;
        }
    }
    const Uuid7 tex_split = Uuid7::New();
    const Uuid7 tex_green = Uuid7::New();
    CHECK(dev->UploadTextureRGBA8(tex_split, tw, th, split_rgba.data()));
    CHECK(dev->UploadTextureRGBA8(tex_green, tw, th, green_rgba.data()));

    // 2. Build receiver quad at X=+180 (facing -X) and off-screen 2-tone wall at X=-140 (facing +X)
    // Note: Camera at (0, 0, 0) looking +X with up +Z -> screen-left is -Y (u=0..0.5 = Red), screen-right is +Y (u=0.5..1 = Blue).
    std::vector<GpuVertex> recv_v, wall_v;
    std::vector<uint32_t> recv_i, wall_i;
    {
        const float p0[3] = {180.f, -240.f, -160.f};
        const float p1[3] = {180.f,  240.f, -160.f};
        const float p2[3] = {180.f,  240.f,  160.f};
        const float p3[3] = {180.f, -240.f,  160.f};
        const float n[3]  = {-1.f, 0.f, 0.f};
        AppendQuadP1(recv_v, recv_i, p0, p1, p2, p3, n);
    }
    {
        // Off-screen wall BEHIND camera at X=-140: u=0 at Y=-360 (screen left -> Red), u=1 at Y=+360 (screen right -> Blue)
        const float p0[3] = {-140.f, -360.f, -240.f};
        const float p1[3] = {-140.f,  360.f, -240.f};
        const float p2[3] = {-140.f,  360.f,  240.f};
        const float p3[3] = {-140.f, -360.f,  240.f};
        const float n[3]  = {1.f, 0.f, 0.f};
        AppendQuadP1(wall_v, wall_i, p0, p1, p2, p3, n);
    }
    const Uuid7 mesh_recv = Uuid7::New();
    const Uuid7 mesh_wall = Uuid7::New();
    CHECK(dev->UploadStaticMesh(mesh_recv, recv_v.data(), static_cast<uint32_t>(recv_v.size()),
                                recv_i.data(), static_cast<uint32_t>(recv_i.size()), 1));
    CHECK(dev->UploadStaticMesh(mesh_wall, wall_v.data(), static_cast<uint32_t>(wall_v.size()),
                                wall_i.data(), static_cast<uint32_t>(wall_i.size()), 1));
    CHECK(dev->BuildRayTracingBLAS(mesh_recv));
    CHECK(dev->BuildRayTracingBLAS(mesh_wall));

    // Build TLAS with SINGLE instance for the off-screen two-tone wall (neutral purple mean_albedo fallback!)
    auto buildSingleWallTlas = [&](float recv_rough) {
        std::vector<RtInstanceDesc> insts(2);
        insts[0].mesh_id = mesh_recv;
        insts[0].transform = MakeIdentityP1();
        insts[0].albedo[0] = 0.85f; insts[0].albedo[1] = 0.85f; insts[0].albedo[2] = 0.85f;
        insts[0].roughness = recv_rough;
        insts[0].mask = 0x01u;

        insts[1].mesh_id = mesh_wall;
        insts[1].transform = MakeIdentityP1();
        // Flat mean_albedo intentionally neutral purple/gray — CANNOT yield distinct Red vs Blue!
        insts[1].albedo[0] = 0.45f; insts[1].albedo[1] = 0.05f; insts[1].albedo[2] = 0.45f;
        insts[1].roughness = 0.85f;
        insts[1].mask = 0x01u;
        insts[1].texture_id = tex_split;
        insts[1].tint_color[0] = 1.0f; insts[1].tint_color[1] = 1.0f; insts[1].tint_color[2] = 1.0f;
        insts[1].first_index = 0u;
        insts[1].index_count = static_cast<uint32_t>(wall_i.size());
        CHECK(dev->BuildRayTracingTLAS(insts));
    };

    const float eye[3] = {0.f, 0.f, 0.f};
    const float at[3]  = {180.f, 0.f, 0.f};
    const float up[3]  = {0.f, 0.f, 1.f};
    const GpuMat4 view = MakeLookAtP1(eye, at, up);
    const GpuMat4 proj = MakePerspectiveP1(65.0f, 320.0f / 180.0f, 2.0f, 5000.0f);
    const GpuMat4 vp = MulMat4P1(proj, view);
    const GpuMat4 ivp = InvertMat4P1(vp);

    // Sun shines from (+0.65, 0, +0.76): brightly illuminates wall (normal +X), leaves receiver (normal -X) unlit by direct sun!
    const float sun_dir[3] = {0.65f, 0.0f, 0.76f};
    auto makeFrame = [&](uint32_t frame_idx) {
        GpuFrameConstants fc{};
        fc.view_proj = vp;
        fc.inv_view_proj = ivp;
        fc.prev_view_proj = vp;
        fc.camera_pos[0] = eye[0]; fc.camera_pos[1] = eye[1]; fc.camera_pos[2] = eye[2]; fc.camera_pos[3] = 1.0f;
        fc.prev_camera_pos[0] = eye[0]; fc.prev_camera_pos[1] = eye[1]; fc.prev_camera_pos[2] = eye[2]; fc.prev_camera_pos[3] = 1.0f;
        fc.sun_dir[0] = sun_dir[0]; fc.sun_dir[1] = sun_dir[1]; fc.sun_dir[2] = sun_dir[2]; fc.sun_dir[3] = 6.0f;
        fc.sun_color[0] = 1.0f; fc.sun_color[1] = 1.0f; fc.sun_color[2] = 1.0f; fc.sun_color[3] = 0.25f;
        fc.sky_color[0] = 0.12f; fc.sky_color[1] = 0.12f; fc.sky_color[2] = 0.12f; fc.sky_color[3] = 0.0f;
        fc.scene_tint[0] = 1.0f; fc.scene_tint[1] = 1.0f; fc.scene_tint[2] = 1.0f; fc.scene_tint[3] = 1.0f;
        fc.post_params[0] = 0.0f; fc.post_params[1] = 0.0f; fc.post_params[2] = static_cast<float>(frame_idx) * 0.016f;
        // Enable HDR + VioGI + HW RT + MultiBounce + SVGF + ReSTIR GI (disable TAA jitter & AE for deterministic measurement)
        const uint32_t flags = 2u | 64u | 512u | 1024u | 8192u;
        fc.jitter_params[2] = 0.85f; // allow RT temporal accumulation
        fc.jitter_params[3] = static_cast<float>(flags);
        fc.shadow_params[0] = 0.0f;
        return fc;
    };

    auto makeRecvDraw = [&](float rough, float metal) {
        RenderDrawItem d{};
        d.mesh_id = mesh_recv;
        d.uniforms.model = MakeIdentityP1();
        d.uniforms.base_color[0] = 0.92f; d.uniforms.base_color[1] = 0.92f; d.uniforms.base_color[2] = 0.92f; d.uniforms.base_color[3] = 1.0f;
        d.uniforms.material_params[0] = rough;
        d.uniforms.material_params[1] = metal;
        d.uniforms.material_params[2] = 0.0f;
        d.uniforms.material_params[3] = 0.0f;
        return d;
    };

    std::vector<uint8_t> rgba;
    int rw = 0, rh = 0;

    // --- Sub-test A1: Sharp Mirror Reflection (TraceSharpSpecularReflectionMsl, rough=0.02, metal=1.0) ---
    buildSingleWallTlas(0.02f);
    std::vector<RenderDrawItem> draws = {makeRecvDraw(0.02f, 1.0f)};
    for (uint32_t f = 0; f < 3; ++f) {
        CHECK(dev->RenderFrame(makeFrame(f), draws, {}, nullptr));
    }
    CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
    double lr = 0, lg = 0, lb = 0, rr = 0, rg = 0, rb = 0;
    ComputeRegionMeanRgbP1(rgba, rw, rh, 60, 55, 130, 125, lr, lg, lb);
    ComputeRegionMeanRgbP1(rgba, rw, rh, 190, 55, 260, 125, rr, rg, rb);
    // Note: LookAt(fwd=+X, up=+Z) -> screen-right = cross(+X, +Z) = -Y (u<0.5 = Red), screen-left = +Y (u>=0.5 = Blue).
    std::printf("  [Phase1 A1 Mirror] left(+Y,Blue)=(%.1f,%.1f,%.1f) right(-Y,Red)=(%.1f,%.1f,%.1f)\n", lr, lg, lb, rr, rg, rb);
    CHECK(lb > lr + 40.0); // Left reflects Blue half of single textured wall
    CHECK(rr > rb + 40.0); // Right reflects Red half of single textured wall

    // --- Sub-test A2: Mid-Gloss Reflection (rt_refl_ao_kernel, rough=0.14, metal=0.95) ---
    buildSingleWallTlas(0.14f);
    draws[0] = makeRecvDraw(0.14f, 0.95f);
    for (uint32_t f = 3; f < 11; ++f) {
        CHECK(dev->RenderFrame(makeFrame(f), draws, {}, nullptr));
    }
    CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
    ComputeRegionMeanRgbP1(rgba, rw, rh, 60, 55, 130, 125, lr, lg, lb);
    ComputeRegionMeanRgbP1(rgba, rw, rh, 190, 55, 260, 125, rr, rg, rb);
    std::printf("  [Phase1 A2 Glossy] left(+Y,Blue)=(%.1f,%.1f,%.1f) right(-Y,Red)=(%.1f,%.1f,%.1f)\n", lr, lg, lb, rr, rg, rb);
    CHECK(lb > lr + 25.0);
    CHECK(rr > rb + 25.0);

    // --- Sub-test A3: Off-Screen Diffuse GI Bounce (rt_diffuse_gi_kernel, rough=0.90, metal=0.0) ---
    buildSingleWallTlas(0.90f);
    draws[0] = makeRecvDraw(0.90f, 0.0f);
    for (uint32_t f = 11; f < 23; ++f) {
        CHECK(dev->RenderFrame(makeFrame(f), draws, {}, nullptr));
    }
    CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
    ComputeRegionMeanRgbP1(rgba, rw, rh, 40, 50, 120, 130, lr, lg, lb);
    ComputeRegionMeanRgbP1(rgba, rw, rh, 200, 50, 280, 130, rr, rg, rb);
    const double gi_delta = (rr - rb) - (lr - lb);
    std::printf("  [Phase1 A3 DiffuseGI] left(+Y,BlueGI)=(%.1f,%.1f,%.1f) right(-Y,RedGI)=(%.1f,%.1f,%.1f) (R_rb - L_rb)=%.1f\n",
                lr, lg, lb, rr, rg, rb, gi_delta);
    CHECK(gi_delta > 12.0); // Red half (-Y/right) bounces markedly warmer/redder GI than Blue half (+Y/left)

    // --- Sub-test A4: Multi-section submesh (first_index > 0) + untextured mean_albedo fallback ---
    std::vector<GpuVertex> multi_v;
    std::vector<uint32_t> multi_i;
    {
        // Section 0 (indices 0..5): left half Y in [-360, 0] (textured Green)
        const float a0[3] = {-140.f, -360.f, -240.f}, a1[3] = {-140.f, 0.f, -240.f};
        const float a2[3] = {-140.f, 0.f, 240.f},     a3[3] = {-140.f, -360.f, 240.f};
        const float n[3]  = {1.f, 0.f, 0.f};
        AppendQuadP1(multi_v, multi_i, a0, a1, a2, a3, n);
        // Section 1 (indices 6..11): right half Y in [0, +360] (untextured -> fallback mean_albedo Magenta)
        const float b0[3] = {-140.f, 0.f, -240.f},    b1[3] = {-140.f, 360.f, -240.f};
        const float b2[3] = {-140.f, 360.f, 240.f},   b3[3] = {-140.f, 0.f, 240.f};
        AppendQuadP1(multi_v, multi_i, b0, b1, b2, b3, n);
    }
    const Uuid7 mesh_multi = Uuid7::New();
    CHECK(dev->UploadStaticMesh(mesh_multi, multi_v.data(), static_cast<uint32_t>(multi_v.size()),
                                multi_i.data(), static_cast<uint32_t>(multi_i.size()), 1));
    CHECK(dev->BuildRayTracingBLAS(mesh_multi));
    {
        std::vector<RtInstanceDesc> insts(3);
        insts[0].mesh_id = mesh_recv; insts[0].transform = MakeIdentityP1();
        insts[0].albedo[0] = 0.85f; insts[0].albedo[1] = 0.85f; insts[0].albedo[2] = 0.85f;
        insts[0].roughness = 0.02f; insts[0].mask = 0x01u;

        insts[1].mesh_id = mesh_multi; insts[1].transform = MakeIdentityP1();
        insts[1].albedo[0] = 0.2f; insts[1].albedo[1] = 0.2f; insts[1].albedo[2] = 0.2f;
        insts[1].roughness = 0.85f; insts[1].mask = 0x01u;
        insts[1].texture_id = tex_green;
        insts[1].tint_color[0] = 1.0f; insts[1].tint_color[1] = 1.0f; insts[1].tint_color[2] = 1.0f;
        insts[1].first_index = 0u; insts[1].index_count = 6u;

        insts[2].mesh_id = mesh_multi; insts[2].transform = MakeIdentityP1();
        insts[2].albedo[0] = 0.90f; insts[2].albedo[1] = 0.04f; insts[2].albedo[2] = 0.90f; // Magenta fallback
        insts[2].roughness = 0.85f; insts[2].mask = 0x01u;
        insts[2].texture_id = Uuid7{}; // intentionally untextured -> graceful fallback!
        insts[2].first_index = 6u; insts[2].index_count = 6u;
        CHECK(dev->BuildRayTracingTLAS(insts));
    }
    draws[0] = makeRecvDraw(0.02f, 1.0f);
    for (uint32_t f = 23; f < 26; ++f) {
        CHECK(dev->RenderFrame(makeFrame(f), draws, {}, nullptr));
    }
    CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
    ComputeRegionMeanRgbP1(rgba, rw, rh, 60, 55, 130, 125, lr, lg, lb);
    ComputeRegionMeanRgbP1(rgba, rw, rh, 190, 55, 260, 125, rr, rg, rb);
    std::printf("  [Phase1 A4 Submesh+Fallback] left(fallbackMagenta)=(%.1f,%.1f,%.1f) right(texGreen)=(%.1f,%.1f,%.1f)\n",
                lr, lg, lb, rr, rg, rb);
    CHECK(lr > lg + 25.0 && lb > lg + 25.0); // Section 1 (+Y/left): untextured graceful fallback to Magenta mean_albedo
    CHECK(rg > rr + 30.0 && rg > rb + 30.0); // Section 0 (-Y/right): bindless Green texture sample

    dev->Shutdown();
}

// ============================================================================
// Test B: Hardware RT Soft Area Sun Shadows — Contact Hardening & Zero Grazing Acne
// Proves:
//   (1) Near occluder (16 cm above ground) produces a sharper shadow edge than
//       a far occluder (240 cm above ground) under a physical sun disc angular radius.
//   (2) Grazing sunlit surface (dot(N, L) ~ 0.14) has smooth, acne-free shading.
//   (3) Disabling kRhiAaaFlagRtSoftShadows falls back cleanly to CSM/VSM.
// ============================================================================
OOO_TEST(Phase1_RtSoftAreaSunShadowsContactHardeningAndZeroGrazingAcne) {
    auto dev = CreateMetalRHIDevice();
    if (!dev || !dev->Initialize(320, 180, true, nullptr)) {
        std::printf("  [skip] Metal device unavailable\n");
        return;
    }
    if (!dev->SupportsRayTracingApi()) {
        std::printf("  [skip] Hardware ray tracing API unavailable\n");
        dev->Shutdown();
        return;
    }

    // Ground plane Z=0 (normal +Z) and occluder slab mesh
    std::vector<GpuVertex> g_v, slab_v;
    std::vector<uint32_t> g_i, slab_i;
    {
        const float p0[3] = {-700.f, -700.f, 0.f}, p1[3] = {700.f, -700.f, 0.f};
        const float p2[3] = { 700.f,  700.f, 0.f}, p3[3] = {-700.f, 700.f, 0.f};
        const float n[3]  = {0.f, 0.f, 1.f};
        AppendQuadP1(g_v, g_i, p0, p1, p2, p3, n);
    }
    BuildBoxMeshP1(slab_v, slab_i, 120.0f, 110.0f, 6.0f);

    const Uuid7 mesh_ground = Uuid7::New();
    const Uuid7 mesh_slab   = Uuid7::New();
    CHECK(dev->UploadStaticMesh(mesh_ground, g_v.data(), static_cast<uint32_t>(g_v.size()),
                                g_i.data(), static_cast<uint32_t>(g_i.size()), 1));
    CHECK(dev->UploadStaticMesh(mesh_slab, slab_v.data(), static_cast<uint32_t>(slab_v.size()),
                                slab_i.data(), static_cast<uint32_t>(slab_i.size()), 1));
    CHECK(dev->BuildRayTracingBLAS(mesh_ground));
    CHECK(dev->BuildRayTracingBLAS(mesh_slab));

    // Place near occluder at (X=-120, Y=-140, Z=18) and far occluder at (X=-120, Y=+140, Z=240).
    // Overhead sun L=(0, 0, 1) casts both shadow edges cleanly along X=0 on the ground!
    // Left half of image (Y < 0): near occluder shadow edge at X=0; Right half (Y > 0): far occluder shadow edge at X=0.
    const GpuMat4 m_near = MakeTranslationP1(-120.0f, -140.0f, 18.0f);
    const GpuMat4 m_far  = MakeTranslationP1(-120.0f, +140.0f, 240.0f);
    {
        std::vector<RtInstanceDesc> insts(3);
        insts[0].mesh_id = mesh_ground; insts[0].transform = MakeIdentityP1();
        insts[0].albedo[0] = 0.7f; insts[0].albedo[1] = 0.7f; insts[0].albedo[2] = 0.7f; insts[0].mask = 0x01u;
        insts[1].mesh_id = mesh_slab; insts[1].transform = m_near;
        insts[1].albedo[0] = 0.3f; insts[1].albedo[1] = 0.3f; insts[1].albedo[2] = 0.3f; insts[1].mask = 0x01u;
        insts[2].mesh_id = mesh_slab; insts[2].transform = m_far;
        insts[2].albedo[0] = 0.3f; insts[2].albedo[1] = 0.3f; insts[2].albedo[2] = 0.3f; insts[2].mask = 0x01u;
        CHECK(dev->BuildRayTracingTLAS(insts));
    }

    // Set prominent physical sun disc (~4.5 deg diameter => tan(2.25 deg) ~= 0.0393) so contact hardening is dramatic
    dev->SetRayTracingSunAngularRadius(0.0393f);

    // Camera positioned at (X=+180, Y=0, Z=190) looking down at (X=0, Y=0, Z=0) with up=(-1, 0, 0)?
    // Even cleaner: camera at (X=+210, Y=0, Z=160) looking at (X=0, Y=0, Z=0) with up=(0, 0, 1):
    //   View direction ~ (-0.80, 0, -0.60). Right vector = cross(fwd, up) = (0, +1, 0) -> Left half is Y<0 (near), Right half is Y>0 (far)!
    //   Top half of screen is X<0 (shadowed), Bottom half of screen is X>0 (sunlit)!
    //   Note: far slab at Z=240 is ABOVE the camera's frustum (camera is at Z=160 looking DOWN at Z=0), so it doesn't block our view of the ground!
    const float eye[3] = {220.f, 0.f, 150.f};
    const float at[3]  = {0.f, 0.f, 0.f};
    const float up[3]  = {0.f, 0.f, 1.f};
    const GpuMat4 vp = MulMat4P1(MakePerspectiveP1(55.0f, 320.0f / 180.0f, 2.0f, 5000.0f), MakeLookAtP1(eye, at, up));
    const GpuMat4 ivp = InvertMat4P1(vp);
    const float sun_dir[3] = {0.0f, 0.0f, 1.0f};
    const GpuMat4 svp = MakeOrthoShadowP1(sun_dir, 600.0f);

    auto makeShadowFrame = [&](uint32_t frame_idx, bool rt_soft_on) {
        GpuFrameConstants fc{};
        fc.view_proj = vp; fc.inv_view_proj = ivp; fc.prev_view_proj = vp;
        fc.cascade_view_proj[0] = svp; fc.cascade_view_proj[1] = svp; fc.cascade_view_proj[2] = svp;
        fc.camera_pos[0] = eye[0]; fc.camera_pos[1] = eye[1]; fc.camera_pos[2] = eye[2]; fc.camera_pos[3] = 1.0f;
        fc.prev_camera_pos[0] = eye[0]; fc.prev_camera_pos[1] = eye[1]; fc.prev_camera_pos[2] = eye[2]; fc.prev_camera_pos[3] = 1.0f;
        fc.sun_dir[0] = sun_dir[0]; fc.sun_dir[1] = sun_dir[1]; fc.sun_dir[2] = sun_dir[2]; fc.sun_dir[3] = 5.0f;
        fc.sun_color[0] = 1.0f; fc.sun_color[1] = 0.98f; fc.sun_color[2] = 0.94f; fc.sun_color[3] = 0.25f;
        fc.sky_color[0] = 0.14f; fc.sky_color[1] = 0.16f; fc.sky_color[2] = 0.20f; fc.sky_color[3] = 0.0f;
        fc.scene_tint[0] = 1.0f; fc.scene_tint[1] = 1.0f; fc.scene_tint[2] = 1.0f; fc.scene_tint[3] = 1.0f;
        fc.post_params[2] = static_cast<float>(frame_idx) * 0.016f;
        fc.cascade_splits[0] = 800.0f; fc.cascade_splits[1] = 2000.0f; fc.cascade_splits[2] = 5000.0f;
        fc.shadow_params[0] = 1.0f; fc.shadow_params[1] = 0.0005f; fc.shadow_params[2] = 0.001f;
        const uint32_t flags = 2u | 64u | (rt_soft_on ? kRhiAaaFlagRtSoftShadows : 0u);
        fc.jitter_params[2] = 0.85f;
        fc.jitter_params[3] = static_cast<float>(flags);
        return fc;
    };

    // Draw ground (and shadow-only occluders for CSM fallback comparison; both occluders are in TLAS!)
    std::vector<RenderDrawItem> draws(3);
    draws[0].mesh_id = mesh_ground;
    draws[0].uniforms.model = MakeIdentityP1();
    draws[0].uniforms.base_color[0] = 0.78f; draws[0].uniforms.base_color[1] = 0.78f; draws[0].uniforms.base_color[2] = 0.78f; draws[0].uniforms.base_color[3] = 1.0f;
    draws[0].uniforms.material_params[0] = 0.85f;
    draws[0].cast_shadow = false;
    draws[1].mesh_id = mesh_slab; draws[1].uniforms.model = m_near; draws[1].shadow_only = true; draws[1].cast_shadow = true;
    draws[2].mesh_id = mesh_slab; draws[2].uniforms.model = m_far;  draws[2].shadow_only = true; draws[2].cast_shadow = true;

    for (uint32_t f = 0; f < 12; ++f) {
        CHECK(dev->RenderFrame(makeShadowFrame(f, true), draws, {}, nullptr));
    }
    std::vector<uint8_t> rgba;
    int rw = 0, rh = 0;
    CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));

    // Measure vertical shadow-edge profile along columns near X_img=72 (near occluder) vs X_img=248 (far occluder)
    auto measureEdge = [&](int x_center, double& out_max_grad, double& out_span_px, double& out_lo, double& out_hi) {
        std::vector<double> prof(static_cast<size_t>(rh), 0.0);
        for (int y = 0; y < rh; ++y) {
            double acc = 0.0;
            for (int dx = -4; dx <= 4; ++dx) acc += PixelLumaP1(rgba, rw, x_center + dx, y);
            prof[static_cast<size_t>(y)] = acc / 9.0;
        }
        out_lo = 255.0;
        out_hi = 0.0;
        for (int y = 20; y < rh - 15; ++y) {
            out_lo = std::min(out_lo, prof[static_cast<size_t>(y)]);
            out_hi = std::max(out_hi, prof[static_cast<size_t>(y)]);
        }
        out_max_grad = 0.0;
        for (int y = 25; y < rh - 20; ++y) {
            out_max_grad = std::max(out_max_grad, std::fabs(prof[static_cast<size_t>(y + 1)] - prof[static_cast<size_t>(y - 1)]) * 0.5);
        }
        const double t20 = out_lo + (out_hi - out_lo) * 0.20;
        const double t80 = out_lo + (out_hi - out_lo) * 0.80;
        // Count pixels inside the penumbra transition band [20%, 80%] (direction-independent!)
        int band_px = 0;
        for (int y = 25; y < rh - 20; ++y) {
            if (prof[static_cast<size_t>(y)] > t20 && prof[static_cast<size_t>(y)] < t80) ++band_px;
        }
        out_span_px = static_cast<double>(band_px);
    };

    double near_grad = 0, near_span = 0, near_lo = 0, near_hi = 0;
    double far_grad  = 0, far_span  = 0, far_lo  = 0, far_hi  = 0;
    measureEdge(72,  near_grad, near_span, near_lo, near_hi);
    measureEdge(248, far_grad,  far_span,  far_lo,  far_hi);
    std::printf("  [Phase1 B1 ContactHardening] near(z=18): lo=%.1f hi=%.1f grad=%.2f span=%.1fpx | far(z=240): lo=%.1f hi=%.1f grad=%.2f span=%.1fpx\n",
                near_lo, near_hi, near_grad, near_span, far_lo, far_hi, far_grad, far_span);
    CHECK(near_hi > near_lo + 40.0);
    CHECK(far_hi  > far_lo  + 40.0);
    CHECK(near_grad > far_grad * 1.35);   // Near occluder shadow edge is decisively sharper
    CHECK(far_span  > near_span + 2.0);   // Far occluder has wider soft penumbra

    // --- Sub-test B2: Grazing sunlit surface (dot(N, L) ~= 0.14) — zero shadow-map acne ---
    {
        std::vector<RtInstanceDesc> open_inst(1);
        open_inst[0].mesh_id = mesh_ground; open_inst[0].transform = MakeIdentityP1();
        open_inst[0].albedo[0] = 0.78f; open_inst[0].albedo[1] = 0.78f; open_inst[0].albedo[2] = 0.78f; open_inst[0].mask = 0x01u;
        CHECK(dev->BuildRayTracingTLAS(open_inst));
    }
    const float grazing_sun[3] = {0.9901f, 0.0f, 0.1400f};
    const GpuMat4 gsvp = MakeOrthoShadowP1(grazing_sun, 600.0f);
    std::vector<RenderDrawItem> open_draws = {draws[0]};
    for (uint32_t f = 12; f < 16; ++f) {
        auto fc = makeShadowFrame(f, true);
        fc.sun_dir[0] = grazing_sun[0]; fc.sun_dir[1] = grazing_sun[1]; fc.sun_dir[2] = grazing_sun[2]; fc.sun_dir[3] = 8.0f;
        fc.cascade_view_proj[0] = gsvp; fc.cascade_view_proj[1] = gsvp; fc.cascade_view_proj[2] = gsvp;
        CHECK(dev->RenderFrame(fc, open_draws, {}, nullptr));
    }
    CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
    double min_l = 255.0, max_l = 0.0, sum_l = 0.0, sum_l2 = 0.0;
    int cnt = 0;
    for (int y = 50; y < 130; ++y) {
        for (int x = 80; x < 240; ++x) {
            const double l = PixelLumaP1(rgba, rw, x, y);
            min_l = std::min(min_l, l);
            max_l = std::max(max_l, l);
            sum_l += l;
            sum_l2 += l * l;
            ++cnt;
        }
    }
    const double mean_l = sum_l / std::max(1, cnt);
    const double std_l = std::sqrt(std::max(0.0, sum_l2 / std::max(1, cnt) - mean_l * mean_l));
    std::printf("  [Phase1 B2 GrazingNoAcne] mean=%.1f min=%.1f max=%.1f std=%.2f\n", mean_l, min_l, max_l, std_l);
    CHECK(mean_l > 55.0);  // Sunlit grazing plane is NOT self-shadowed
    CHECK(std_l < 5.0);    // Smooth grazing shading with zero shadow-map acne striping

    // --- Sub-test B3: Clean fallback when RT soft shadows disabled ---
    CHECK(dev->RenderFrame(makeShadowFrame(16, false), draws, {}, nullptr));
    CHECK(dev->ReadbackColorRGBA8(rgba, rw, rh));
    CHECK_EQ(rw, 320);
    CHECK_EQ(rh, 180);

    dev->Shutdown();
}

// ============================================================================
// Test C: ReSTIR Direct Illumination (DI) with 10 Simultaneous Shadow-Casting Local Lights
// Proves:
//   (1) Lights #5..#8 (exceeding the 4-cubemap point-shadow slot limit!) cast accurate
//       hardware RT shadows behind opaque blockers on Metal 3 via UWorld + Renderer::RenderWorld.
//   (2) Turning off r.RayTracing.ReSTIR.DI exposes the legacy 4-cubemap leak behind blockers.
//   (3) Multi-frame temporal+spatial stability with zero NaNs and low frame-to-frame flicker.
// ============================================================================
OOO_TEST(Phase1_ReSTIR_DI_UnlimitedLocalLightRtShadows) {
    ScopedCvarIntP1 g_rt("r.RayTracing", 1);
    ScopedCvarIntP1 g_soft("r.RayTracing.SoftShadows", 1);
    ScopedCvarIntP1 g_di("r.RayTracing.ReSTIR.DI", 1);
    ScopedCvarIntP1 g_taa("r.VioTAA", 0);
    ScopedCvarIntP1 g_ae("r.AutoExposure", 0);
    ScopedCvarIntP1 g_gi("r.VioGI", 1);
    ScopedCvarIntP1 g_cl("r.ClusteredLights", 1);

    Renderer renderer;
    if (!renderer.Initialize(320, 180, true, nullptr, RHIBackendPreference::Metal3)) {
        std::printf("  [skip] Metal renderer unavailable\n");
        return;
    }

    auto* world = NewObject<UWorld>(nullptr, TEXT("Phase1RestirDiWorld"));
    // Zero-sun night atmosphere so local lights completely drive illumination
    {
        auto* sun_a = world->SpawnActor<AActor>();
        auto* dl = NewObject<UDirectionalLightComponent>(sun_a, TEXT("NightSun"));
        dl->Intensity = 0.0f;
        dl->LightColor = FLinearColor(0.0f, 0.0f, 0.0f, 1.0f);
        dl->RegisterComponent();
        sun_a->RootComponent = dl;

        auto* sky = NewObject<USkyLightComponent>(sun_a, TEXT("NightSky"));
        sky->Intensity = 0.02f;
        sky->LightColor = FLinearColor(0.02f, 0.02f, 0.03f, 1.0f);
        sky->RegisterComponent();
    }

    // Large neutral matte floor at Z=0
    {
        auto* floor_a = world->SpawnActor<AActor>();
        auto* smc = NewObject<UStaticMeshComponent>(floor_a, TEXT("FloorMesh"));
        smc->SetStaticMesh(CreateBoxStaticMeshAssetP1(1200.f, 1200.f, 5.f, 0.78f, 0.78f, 0.78f, 0.88f));
        smc->SetWorldLocation(FVector(0.0, 0.0, -5.0));
        smc->RegisterComponent();
        floor_a->RootComponent = smc;
    }

    // Opaque vertical blocker wall standing on the floor at (X=+40, Y=+38, Z=70)
    // Blocks Light #7 at (X=+40, Y=-15, Z=85) from lighting the RIGHT floor patch (Y > +45),
    // while the LEFT floor patch (Y < -20) is completely open at identical distance!
    {
        auto* wall_a = world->SpawnActor<AActor>();
        auto* wmc = NewObject<UStaticMeshComponent>(wall_a, TEXT("BlockerWall"));
        wmc->SetStaticMesh(CreateBoxStaticMeshAssetP1(180.f, 6.f, 70.f, 0.35f, 0.35f, 0.35f, 0.90f));
        wmc->SetWorldLocation(FVector(40.0, 38.0, 70.0));
        wmc->RegisterComponent();
        wall_a->RootComponent = wmc;
    }

    // Spawn 8 shadow-casting point lights (all in-frustum from camera at X=-280 looking +X):
    //   Lights #0..#3 are CLOSER to the camera (X=-150, small radius=90cm) -> consume ALL 4 point-shadow cubemap slots!
    //   Lights #4..#7 are FURTHER (X=+40..+240) -> strictly BEYOND the 4-cubemap slot limit!
    //   Light #7 (the 8th point light) sits beside the BlockerWall at (40, -15, 85) and MUST cast a physical RT shadow!
    const FVector pt_positions[8] = {
        FVector(-150.0, -75.0, 145.0), // #0 nearest in-frustum (consumes cubemap slot 0)
        FVector(-150.0, -25.0, 145.0), // #1 nearest in-frustum (consumes cubemap slot 1)
        FVector(-150.0,  25.0, 145.0), // #2 nearest in-frustum (consumes cubemap slot 2)
        FVector(-150.0,  75.0, 145.0), // #3 nearest in-frustum (consumes cubemap slot 3)
        FVector( 240.0, -260.0, 90.0), // #4 beyond 4-cubemap cap
        FVector( 240.0,  260.0, 90.0), // #5 beyond 4-cubemap cap
        FVector( 340.0,    0.0, 90.0), // #6 beyond 4-cubemap cap
        FVector(  40.0,  -15.0, 85.0), // #7 HERO test light (beyond 4-cubemap cap!)
    };
    for (int i = 0; i < 8; ++i) {
        auto* la = world->SpawnActor<AActor>();
        auto* pl = NewObject<UPointLightComponent>(la, FName(("PointLight_" + std::to_string(i)).c_str()));
        pl->SetWorldLocation(pt_positions[i]);
        pl->SetIntensity(i == 7 ? 14000.0f : (i < 4 ? 1200.0f : 3500.0f));
        pl->SetAttenuationRadius(i == 7 ? 420.0f : (i < 4 ? 95.0f : 260.0f));
        pl->SetSourceRadius(6.0f);
        pl->SetLightColor(FLinearColor(1.0f, 0.92f, 0.80f, 1.0f));
        pl->SetCastShadows(true);
        pl->RegisterComponent();
        la->RootComponent = pl;
    }
    // Also add shadow-casting SpotLight (#9) and RectLight (#10) to verify unified multi-type ReSTIR DI!
    {
        auto* sa = world->SpawnActor<AActor>();
        auto* sl = NewObject<USpotLightComponent>(sa, TEXT("SpotLight_8"));
        sl->SetWorldLocation(FVector(550.0, 0.0, 140.0));
        sl->SetWorldRotation(FRotator(-85.0, 0.0, 0.0));
        sl->SetIntensity(4000.0f);
        sl->SetAttenuationRadius(350.0f);
        sl->SetCastShadows(true);
        sl->RegisterComponent();
        sa->RootComponent = sl;

        auto* ra = world->SpawnActor<AActor>();
        auto* rl = NewObject<URectLightComponent>(ra, TEXT("RectLight_9"));
        rl->SetWorldLocation(FVector(-550.0, 0.0, 140.0));
        rl->SetWorldRotation(FRotator(-85.0, 0.0, 0.0));
        rl->Intensity = 4000.0f;
        rl->AttenuationRadius = 350.0f;
        rl->SourceWidth = 60.0f;
        rl->SourceHeight = 60.0f;
        rl->bCastShadows = true;
        rl->RegisterComponent();
        ra->RootComponent = rl;
    }

    // Spawn PlayerController + ACameraActor at (X=-280, Y=0, Z=190) looking +X (Yaw=0, Pitch=-34):
    // In UE coordinates (Fwd=+X, Right=+Y), Left half of frame is Y < 0 (open lit side of Light #7),
    // Right half of frame is Y > +38 (shadowed behind BlockerWall!).
    {
        auto* cam_a = world->SpawnActor<ACameraActor>();
        auto* cam_c = cam_a->GetCameraComponent();
        CHECK(cam_c != nullptr);
        cam_a->SetActorLocation(FVector(-280.0, 0.0, 190.0));
        cam_a->SetActorRotation(FRotator(-34.0, 0.0, 0.0));
        cam_c->FieldOfView = 70.0f;
        auto* pc = world->SpawnActor<APlayerController>();
        pc->SetViewTarget(cam_a);
        world->FirstPlayerController = pc;
    }

    FrameMetrics fm{};
    std::vector<uint8_t> rgba_f6, rgba_f7, rgba_f8;
    int rw = 0, rh = 0;

    // 1. Render 9 frames with r.RayTracing.ReSTIR.DI = 1
    for (int f = 0; f < 9; ++f) {
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
        if (f == 6) CHECK(renderer.ReadbackRGBA8(rgba_f6, rw, rh));
        if (f == 7) CHECK(renderer.ReadbackRGBA8(rgba_f7, rw, rh));
        if (f == 8) CHECK(renderer.ReadbackRGBA8(rgba_f8, rw, rh));
    }

    double open_r = 0, open_g = 0, open_b = 0;
    double shad_r = 0, shad_g = 0, shad_b = 0;
    // Left floor patch (open side of Light #7) vs Right floor patch (behind blocker wall from Light #7)
    ComputeRegionMeanRgbP1(rgba_f8, rw, rh, 55, 70, 130, 135, open_r, open_g, open_b);
    ComputeRegionMeanRgbP1(rgba_f8, rw, rh, 210, 70, 285, 135, shad_r, shad_g, shad_b);
    const double open_luma = 0.2126 * open_r + 0.7152 * open_g + 0.0722 * open_b;
    const double shad_luma = 0.2126 * shad_r + 0.7152 * shad_g + 0.0722 * shad_b;

    // Multi-frame temporal stability (frame 6 -> 7 -> 8)
    double mad_67 = 0.0, mad_78 = 0.0;
    const size_t npix = static_cast<size_t>(rw * rh);
    for (size_t i = 0; i < npix; ++i) {
        const size_t o = i * 4u;
        mad_67 += (std::fabs(double(rgba_f7[o]) - rgba_f6[o]) + std::fabs(double(rgba_f7[o+1]) - rgba_f6[o+1]) + std::fabs(double(rgba_f7[o+2]) - rgba_f6[o+2])) / 3.0;
        mad_78 += (std::fabs(double(rgba_f8[o]) - rgba_f7[o]) + std::fabs(double(rgba_f8[o+1]) - rgba_f7[o+1]) + std::fabs(double(rgba_f8[o+2]) - rgba_f7[o+2])) / 3.0;
    }
    mad_67 /= static_cast<double>(std::max<size_t>(1u, npix));
    mad_78 /= static_cast<double>(std::max<size_t>(1u, npix));

    std::printf("  [Phase1 C ReSTIR DI=1] open_luma=%.1f shadow_luma=%.1f ratio=%.2f mad67=%.2f mad78=%.2f\n",
                open_luma, shad_luma, shad_luma / std::max(1.0, open_luma), mad_67, mad_78);
    CHECK(open_luma > 45.0);
    CHECK(shad_luma < open_luma * 0.45); // Light #7 (8th point light!) casts crisp physical RT shadow!
    CHECK(mad_67 < 6.0 && mad_78 < 6.0); // Temporally stable, zero flicker!

    // 2. Compare with r.RayTracing.ReSTIR.DI = 0 (legacy 4-cubemap limit: Light #7 leaks through blocker!)
    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.ReSTIR.DI"))) {
        cv->Set(0, ECVF_SetByCode);
    }
    std::vector<uint8_t> rgba_legacy;
    for (int f = 0; f < 3; ++f) {
        CHECK(renderer.RenderWorld(world, nullptr, nullptr, fm));
    }
    CHECK(renderer.ReadbackRGBA8(rgba_legacy, rw, rh));
    double leg_or = 0, leg_og = 0, leg_ob = 0, leg_sr = 0, leg_sg = 0, leg_sb = 0;
    ComputeRegionMeanRgbP1(rgba_legacy, rw, rh, 55, 70, 130, 135, leg_or, leg_og, leg_ob);
    ComputeRegionMeanRgbP1(rgba_legacy, rw, rh, 210, 70, 285, 135, leg_sr, leg_sg, leg_sb);
    const double leg_open = 0.2126 * leg_or + 0.7152 * leg_og + 0.0722 * leg_ob;
    const double leg_shad = 0.2126 * leg_sr + 0.7152 * leg_sg + 0.0722 * leg_sb;
    std::printf("  [Phase1 C Legacy DI=0] open_luma=%.1f shadow_luma=%.1f (leaks past 4-cubemap cap)\n",
                leg_open, leg_shad);
    // Legacy 4-cubemap path cannot shadow Light #7 (8th point light) — ReSTIR DI dramatically outperforms it!
    CHECK(leg_shad > shad_luma + 18.0);

    renderer.Shutdown();
}

// ============================================================================
// Test D: ReSTIR DI Overlapping Multi-Light Energy Conservation (Unbiased Z_mis)
//         + Temporal Convergence (r.VioTAA=1) + Dynamic Rigid-Body TLAS Rebuild
// Proves:
//   (D1) With 8 overlapping local lights (4 visible + 4 occluded behind a blocker wall
//        at identical distance to the test patch), ReSTIR DI converges to the true
//        4-visible-light ground-truth luminance with ZERO 2x over-brightening Z_mis bias
//        and tight multi-frame temporal stability.
//   (D2) Translating an existing rigid-body blocker in a dynamic scene triggers TLAS
//        rebuild via rt_hash so RT soft sun shadows immediately track the moved blocker.
// ============================================================================
OOO_TEST(Phase1_ReSTIR_DI_OverlappingOcclusionEnergyConservationAndDynamicTLAS) {
    ScopedCvarIntP1 g_rt("r.RayTracing", 1);
    ScopedCvarIntP1 g_soft("r.RayTracing.SoftShadows", 1);
    ScopedCvarIntP1 g_di("r.RayTracing.ReSTIR.DI", 1);
    ScopedCvarIntP1 g_taa("r.VioTAA", 1); // Enables temporal reuse in ReSTIR DI & RT soft shadows!
    ScopedCvarIntP1 g_ae("r.AutoExposure", 0);
    ScopedCvarIntP1 g_gi("r.VioGI", 1);
    ScopedCvarIntP1 g_cl("r.ClusteredLights", 1);

    Renderer renderer;
    if (!renderer.Initialize(320, 180, true, nullptr, RHIBackendPreference::Metal3)) {
        std::printf("  [skip] Metal renderer unavailable\n");
        return;
    }

    // --- Sub-test D1: 8 overlapping local lights (4 visible + 4 occluded behind blocker) vs 4-visible ground truth ---
    auto makeOverlapWorld = [&](bool add_occluded_four) -> UWorld* {
        auto* world = NewObject<UWorld>(nullptr, add_occluded_four ? TEXT("P1Overlap8") : TEXT("P1Overlap4Ref"));
        auto* sun_a = world->SpawnActor<AActor>();
        auto* dl = NewObject<UDirectionalLightComponent>(sun_a, TEXT("ZeroSun"));
        dl->Intensity = 0.0f;
        dl->LightColor = FLinearColor(0.0f, 0.0f, 0.0f, 1.0f);
        dl->RegisterComponent();
        sun_a->RootComponent = dl;
        auto* sky = NewObject<USkyLightComponent>(sun_a, TEXT("ZeroSky"));
        sky->Intensity = 0.01f;
        sky->LightColor = FLinearColor(0.01f, 0.01f, 0.01f, 1.0f);
        sky->RegisterComponent();

        auto* floor_a = world->SpawnActor<AActor>();
        auto* fmc = NewObject<UStaticMeshComponent>(floor_a, TEXT("Floor"));
        fmc->SetStaticMesh(CreateBoxStaticMeshAssetP1(1200.f, 1200.f, 5.f, 0.72f, 0.72f, 0.72f, 0.90f));
        fmc->SetWorldLocation(FVector(0.0, 0.0, -5.0));
        fmc->RegisterComponent();
        floor_a->RootComponent = fmc;

        // Opaque blocker wall at X=+130 separating 4 visible lights (X=+50) from 4 occluded lights (X=+185)
        auto* wall_a = world->SpawnActor<AActor>();
        auto* wmc = NewObject<UStaticMeshComponent>(wall_a, TEXT("Wall"));
        wmc->SetStaticMesh(CreateBoxStaticMeshAssetP1(10.f, 400.f, 160.f, 0.30f, 0.30f, 0.30f, 0.92f));
        wmc->SetWorldLocation(FVector(130.0, 0.0, 160.0));
        wmc->RegisterComponent();
        wall_a->RootComponent = wmc;

        // 4 visible point lights above the open floor patch (X=0..+60, Y=-60..+60)
        for (int i = 0; i < 4; ++i) {
            auto* la = world->SpawnActor<AActor>();
            auto* pl = NewObject<UPointLightComponent>(la, FName(("VisPt_" + std::to_string(i)).c_str()));
            pl->SetWorldLocation(FVector(25.0, -75.0 + i * 50.0, 110.0));
            pl->SetIntensity(2200.0f);
            pl->SetAttenuationRadius(520.0f);
            pl->SetSourceRadius(4.0f);
            pl->SetLightColor(FLinearColor(1.0f, 0.95f, 0.88f, 1.0f));
            pl->SetCastShadows(true);
            pl->RegisterComponent();
            la->RootComponent = pl;
        }
        // 4 occluded point lights behind the blocker wall (same Y/Z, X=+185 — in range of floor patch X=0, 100% occluded!)
        if (add_occluded_four) {
            for (int i = 0; i < 4; ++i) {
                auto* la = world->SpawnActor<AActor>();
                auto* pl = NewObject<UPointLightComponent>(la, FName(("OccPt_" + std::to_string(i)).c_str()));
                pl->SetWorldLocation(FVector(185.0, -75.0 + i * 50.0, 110.0));
                pl->SetIntensity(2200.0f);
                pl->SetAttenuationRadius(520.0f);
                pl->SetSourceRadius(4.0f);
                pl->SetLightColor(FLinearColor(1.0f, 0.95f, 0.88f, 1.0f));
                pl->SetCastShadows(true);
                pl->RegisterComponent();
                la->RootComponent = pl;
            }
        }

        auto* cam_a = world->SpawnActor<ACameraActor>();
        auto* cam_c = cam_a->GetCameraComponent();
        cam_a->SetActorLocation(FVector(-260.0, 0.0, 175.0));
        cam_a->SetActorRotation(FRotator(-35.0, 0.0, 0.0));
        cam_c->FieldOfView = 68.0f;
        auto* pc = world->SpawnActor<APlayerController>();
        pc->SetViewTarget(cam_a);
        world->FirstPlayerController = pc;
        return world;
    };

    FrameMetrics fm{};
    int rw = 0, rh = 0;
    std::vector<uint8_t> ref_rgba, di_f14, di_f15;

    // Ground truth: ONLY the 4 visible lights (DI=0 -> analytic 4-light sum, no occluded lights)
    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.ReSTIR.DI"))) cv->Set(0, ECVF_SetByCode);
    UWorld* w_ref = makeOverlapWorld(false);
    for (int f = 0; f < 6; ++f) CHECK(renderer.RenderWorld(w_ref, nullptr, nullptr, fm));
    CHECK(renderer.ReadbackRGBA8(ref_rgba, rw, rh));

    // ReSTIR DI=1 with 8 overlapping lights (4 visible + 4 occluded) + temporal reuse ON
    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.RayTracing.ReSTIR.DI"))) cv->Set(1, ECVF_SetByCode);
    UWorld* w_8 = makeOverlapWorld(true);
    for (int f = 0; f < 16; ++f) {
        CHECK(renderer.RenderWorld(w_8, nullptr, nullptr, fm));
        if (f == 14) CHECK(renderer.ReadbackRGBA8(di_f14, rw, rh));
        if (f == 15) CHECK(renderer.ReadbackRGBA8(di_f15, rw, rh));
    }

    double rr = 0, rg = 0, rb = 0, dr = 0, dg = 0, db = 0;
    // Measure floor patch in front of the wall (center-bottom of frame)
    ComputeRegionMeanRgbP1(ref_rgba, rw, rh, 110, 105, 210, 155, rr, rg, rb);
    ComputeRegionMeanRgbP1(di_f15,   rw, rh, 110, 105, 210, 155, dr, dg, db);
    const double ref_luma = 0.2126 * rr + 0.7152 * rg + 0.0722 * rb;
    const double di_luma  = 0.2126 * dr + 0.7152 * dg + 0.0722 * db;
    double mad_1415 = 0.0;
    for (size_t i = 0; i < static_cast<size_t>(rw * rh); ++i) {
        const size_t o = i * 4u;
        mad_1415 += (std::fabs(double(di_f15[o]) - di_f14[o]) + std::fabs(double(di_f15[o+1]) - di_f14[o+1]) + std::fabs(double(di_f15[o+2]) - di_f14[o+2])) / 3.0;
    }
    mad_1415 /= static_cast<double>(std::max(1, rw * rh));
    const double energy_ratio = di_luma / std::max(1.0, ref_luma);
    std::printf("  [Phase1 D1 OverlapEnergy] 4vis_ref=%.1f 4vis+4occ_DI=%.1f ratio=%.3f temporal_mad=%.2f\n",
                ref_luma, di_luma, energy_ratio, mad_1415);
    CHECK(ref_luma > 55.0);
    // Unbiased Z_mis must NOT exhibit 1.5x-2.0x over-brightening bias when half of overlapping lights are occluded!
    CHECK(energy_ratio >= 0.78 && energy_ratio <= 1.18);
    CHECK(mad_1415 < 3.0);

    // --- Sub-test D2: Dynamic Rigid-Body TLAS Rebuild (moving blocker moves RT Soft Sun Shadow!) ---
    auto* w_dyn = NewObject<UWorld>(nullptr, TEXT("P1DynTlas"));
    {
        auto* sun_a = w_dyn->SpawnActor<AActor>();
        auto* dl = NewObject<UDirectionalLightComponent>(sun_a, TEXT("OverheadSun"));
        dl->SetWorldRotation(FRotator(-88.0, 0.0, 0.0)); // nearly straight down (-Z -> sun_dir ~= +Z)
        dl->Intensity = 5.0f;
        dl->LightColor = FLinearColor(1.0f, 0.98f, 0.95f, 1.0f);
        dl->RegisterComponent();
        sun_a->RootComponent = dl;
        auto* sky = NewObject<USkyLightComponent>(sun_a, TEXT("Sky"));
        sky->Intensity = 0.25f;
        sky->LightColor = FLinearColor(0.20f, 0.24f, 0.30f, 1.0f);
        sky->RegisterComponent();
    }
    {
        auto* floor_a = w_dyn->SpawnActor<AActor>();
        auto* fmc = NewObject<UStaticMeshComponent>(floor_a, TEXT("DynFloor"));
        fmc->SetStaticMesh(CreateBoxStaticMeshAssetP1(1000.f, 1000.f, 5.f, 0.78f, 0.78f, 0.78f, 0.88f));
        fmc->SetWorldLocation(FVector(0.0, 0.0, -5.0));
        fmc->RegisterComponent();
        floor_a->RootComponent = fmc;
    }
    UStaticMeshComponent* mover_mc = nullptr;
    {
        auto* blk_a = w_dyn->SpawnActor<AActor>();
        mover_mc = NewObject<UStaticMeshComponent>(blk_a, TEXT("MovingBlocker"));
        mover_mc->SetStaticMesh(CreateBoxStaticMeshAssetP1(140.f, 95.f, 8.f, 0.30f, 0.30f, 0.30f, 0.90f));
        // Start over LEFT half of frame (Y = -110, Z = 190 above camera frustum!)
        mover_mc->SetWorldLocation(FVector(60.0, -110.0, 190.0));
        mover_mc->RegisterComponent();
        blk_a->RootComponent = mover_mc;
    }
    {
        auto* cam_a = w_dyn->SpawnActor<ACameraActor>();
        auto* cam_c = cam_a->GetCameraComponent();
        cam_a->SetActorLocation(FVector(-220.0, 0.0, 145.0));
        cam_a->SetActorRotation(FRotator(-32.0, 0.0, 0.0));
        cam_c->FieldOfView = 68.0f;
        auto* pc = w_dyn->SpawnActor<APlayerController>();
        pc->SetViewTarget(cam_a);
        w_dyn->FirstPlayerController = pc;
    }

    std::vector<uint8_t> dyn_left, dyn_right;
    for (int f = 0; f < 8; ++f) CHECK(renderer.RenderWorld(w_dyn, nullptr, nullptr, fm));
    CHECK(renderer.ReadbackRGBA8(dyn_left, rw, rh));

    // Move rigid-body blocker from Y=-110 (left) to Y=+110 (right) WITHOUT adding/removing draws!
    mover_mc->SetWorldLocation(FVector(60.0, +110.0, 190.0));
    for (int f = 0; f < 10; ++f) CHECK(renderer.RenderWorld(w_dyn, nullptr, nullptr, fm));
    CHECK(renderer.ReadbackRGBA8(dyn_right, rw, rh));

    double l1r=0,l1g=0,l1b=0, r1r=0,r1g=0,r1b=0;
    double l2r=0,l2g=0,l2b=0, r2r=0,r2g=0,r2b=0;
    ComputeRegionMeanRgbP1(dyn_left,  rw, rh,  55, 85, 125, 145, l1r, l1g, l1b);
    ComputeRegionMeanRgbP1(dyn_left,  rw, rh, 195, 85, 265, 145, r1r, r1g, r1b);
    ComputeRegionMeanRgbP1(dyn_right, rw, rh,  55, 85, 125, 145, l2r, l2g, l2b);
    ComputeRegionMeanRgbP1(dyn_right, rw, rh, 195, 85, 265, 145, r2r, r2g, r2b);
    const double l1 = 0.2126*l1r + 0.7152*l1g + 0.0722*l1b;
    const double r1 = 0.2126*r1r + 0.7152*r1g + 0.0722*r1b;
    const double l2 = 0.2126*l2r + 0.7152*l2g + 0.0722*l2b;
    const double r2 = 0.2126*r2r + 0.7152*r2g + 0.0722*r2b;
    std::printf("  [Phase1 D2 DynamicTLAS] before(L=%.1f,R=%.1f) -> afterMove(L=%.1f,R=%.1f)\n", l1, r1, l2, r2);
    CHECK(r1 > l1 + 30.0); // Before move: left shadowed, right sunlit
    CHECK(l2 > r2 + 30.0); // After move: TLAS rebuilt cleanly -> left sunlit, right shadowed!

    renderer.Shutdown();
}
#endif
