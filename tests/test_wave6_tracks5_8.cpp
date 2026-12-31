#include "test_framework.h"
#include "test_platform_helpers.h"

#include "ooovio/mcp_server.h"
#include "ooovio/renderer.h"
#include "ooovio/rhi.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/rhi_vulkan.h"
#include "ooovio/telemetry.h"
#include "ooovio/vio_media.h"
#include "ooovio/vio_meshlet.h"
#include "ooovio/vio_physics_wave6.h"
#include "ooovio/vio_sdf_gi.h"
#include "ooovio/vio_usd.h"

#include "ue/Animation/AnimSequence.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Camera/CameraComponent.h"
#include "ue/Components/DirectionalLightComponent.h"
#include "ue/Components/SkyLightComponent.h"
#include "ue/Components/StaticMeshComponent.h"
#include "ue/Dom/JsonObject.h"
#include "ue/Engine/SkeletalMesh.h"
#include "ue/Engine/StaticMesh.h"
#include "ue/Engine/World.h"
#include "ue/GameFramework/PlayerController.h"
#include "ue/Materials/MaterialInstanceDynamic.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace ooovio;

static const std::string kWave6ArtifactDir2 = ooovio_test::ArtifactDir();

GpuMat4 MulMat4W6B(const GpuMat4& a, const GpuMat4& b) {
    GpuMat4 r{};
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            float s = 0.f;
            for (int k = 0; k < 4; ++k) s += a.m[k * 4 + row] * b.m[c * 4 + k];
            r.m[c * 4 + row] = s;
        }
    }
    return r;
}

GpuMat4 MakeLookAtW6B(const FVector& eye, const FVector& target) {
    FVector fwd = (target - eye).GetSafeNormal();
    FVector right = FVector::CrossProduct(fwd, FVector(0.0, 0.0, 1.0)).GetSafeNormal();
    FVector up = FVector::CrossProduct(right, fwd).GetSafeNormal();
    GpuMat4 V{};
    V.m[0] = static_cast<float>(right.X); V.m[4] = static_cast<float>(right.Y); V.m[8]  = static_cast<float>(right.Z); V.m[12] = static_cast<float>(-FVector::DotProduct(right, eye));
    V.m[1] = static_cast<float>(up.X);    V.m[5] = static_cast<float>(up.Y);    V.m[9]  = static_cast<float>(up.Z);    V.m[13] = static_cast<float>(-FVector::DotProduct(up, eye));
    V.m[2] = static_cast<float>(fwd.X);   V.m[6] = static_cast<float>(fwd.Y);   V.m[10] = static_cast<float>(fwd.Z);   V.m[14] = static_cast<float>(-FVector::DotProduct(fwd, eye));
    V.m[15] = 1.0f;
    return V;
}

GpuMat4 MakePerspW6B(float fov_deg, float aspect, float zn, float zf) {
    const float f = 1.0f / std::tan(fov_deg * 0.5f * 3.14159265f / 180.0f);
    GpuMat4 P{};
    P.m[0] = f / aspect; P.m[5] = f; P.m[10] = zf / (zf - zn); P.m[11] = 1.0f; P.m[14] = -(zn * zf) / (zf - zn);
    return P;
}

GpuMat4 MakeTranslateScaleW6B(const FVector& pos, const FVector& scl = FVector::OneVector) {
    GpuMat4 M{};
    M.m[0] = static_cast<float>(scl.X);
    M.m[5] = static_cast<float>(scl.Y);
    M.m[10] = static_cast<float>(scl.Z);
    M.m[12] = static_cast<float>(pos.X);
    M.m[13] = static_cast<float>(pos.Y);
    M.m[14] = static_cast<float>(pos.Z);
    M.m[15] = 1.0f;
    return M;
}

GpuMat4 MakeOrthoLightW6B(const FVector& sun_dir, const FVector& center, float he, float zn, float zf) {
    FVector fwd = (-sun_dir).GetSafeNormal();
    FVector up_ref = (std::fabs(fwd.Z) > 0.95) ? FVector(0.0, 1.0, 0.0) : FVector(0.0, 0.0, 1.0);
    FVector right = FVector::CrossProduct(fwd, up_ref).GetSafeNormal();
    FVector up = FVector::CrossProduct(right, fwd).GetSafeNormal();
    FVector eye = center + sun_dir.GetSafeNormal() * (zf * 0.45);
    GpuMat4 V{};
    V.m[0] = static_cast<float>(right.X); V.m[4] = static_cast<float>(right.Y); V.m[8]  = static_cast<float>(right.Z); V.m[12] = static_cast<float>(-FVector::DotProduct(right, eye));
    V.m[1] = static_cast<float>(up.X);    V.m[5] = static_cast<float>(up.Y);    V.m[9]  = static_cast<float>(up.Z);    V.m[13] = static_cast<float>(-FVector::DotProduct(up, eye));
    V.m[2] = static_cast<float>(fwd.X);   V.m[6] = static_cast<float>(fwd.Y);   V.m[10] = static_cast<float>(fwd.Z);   V.m[14] = static_cast<float>(-FVector::DotProduct(fwd, eye));
    V.m[15] = 1.0f;
    GpuMat4 P{};
    P.m[0] = 1.0f / he; P.m[5] = 1.0f / he; P.m[10] = 1.0f / (zf - zn); P.m[14] = -zn / (zf - zn); P.m[15] = 1.0f;
    return MulMat4W6B(P, V);
}

void BuildBoxGpuMeshW6B(float hx, float hy, float hz, uint8_t r, uint8_t g, uint8_t b,
                        std::vector<GpuVertex>& out_v, std::vector<uint32_t>& out_i) {
    out_v.clear(); out_i.clear();
    struct Face { float nx, ny, nz; float p[4][3]; };
    const Face faces[6] = {
        { 0, 0, 1, {{-hx,-hy, hz},{ hx,-hy, hz},{ hx, hy, hz},{-hx, hy, hz}}},
        { 0, 0,-1, {{-hx, hy,-hz},{ hx, hy,-hz},{ hx,-hy,-hz},{-hx,-hy,-hz}}},
        { 1, 0, 0, {{ hx,-hy,-hz},{ hx, hy,-hz},{ hx, hy, hz},{ hx,-hy, hz}}},
        {-1, 0, 0, {{-hx, hy,-hz},{-hx,-hy,-hz},{-hx,-hy, hz},{-hx, hy, hz}}},
        { 0, 1, 0, {{ hx, hy,-hz},{-hx, hy,-hz},{-hx, hy, hz},{ hx, hy, hz}}},
        { 0,-1, 0, {{-hx,-hy,-hz},{ hx,-hy,-hz},{ hx,-hy, hz},{-hx,-hy, hz}}}
    };
    const float uvs[4][2] = {{0,0},{1,0},{1,1},{0,1}};
    for (int f = 0; f < 6; ++f) {
        const uint32_t base = static_cast<uint32_t>(out_v.size());
        for (int c = 0; c < 4; ++c) {
            GpuVertex gv{};
            gv.pos[0] = faces[f].p[c][0]; gv.pos[1] = faces[f].p[c][1]; gv.pos[2] = faces[f].p[c][2];
            gv.u = uvs[c][0]; gv.v = uvs[c][1];
            gv.normal[0] = PackSNorm16(faces[f].nx);
            gv.normal[1] = PackSNorm16(faces[f].ny);
            gv.normal[2] = PackSNorm16(faces[f].nz);
            gv.color[0] = r; gv.color[1] = g; gv.color[2] = b; gv.color[3] = 255u;
            out_v.push_back(gv);
        }
        out_i.push_back(base + 0); out_i.push_back(base + 1); out_i.push_back(base + 2);
        out_i.push_back(base + 0); out_i.push_back(base + 2); out_i.push_back(base + 3);
    }
}

TSharedPtr<FJsonObject> CallMcpW6(McpServer& srv, int id, const std::string& name, const std::string& args_json) {
    std::ostringstream req;
    req << "{\"jsonrpc\":\"2.0\",\"id\":" << id << ",\"method\":\"tools/call\",\"params\":{\"name\":\""
        << name << "\",\"arguments\":" << args_json << "}}";
    std::string resp = srv.HandleJsonRpcMessage(req.str());
    TSharedPtr<FJsonObject> root;
    auto r1 = TJsonReaderFactory<>::Create(FString(resp));
    if (!FJsonSerializer::Deserialize(r1, root) || !root.IsValid()) return nullptr;
    const TSharedPtr<FJsonObject>* res = nullptr;
    if (!root->TryGetObjectField(TEXT("result"), res) || !res || !res->IsValid()) return nullptr;
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!(*res)->TryGetArrayField(TEXT("content"), content) || !content || content->IsEmpty()) return nullptr;
    FString txt;
    if (!(*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) return nullptr;
    TSharedPtr<FJsonObject> payload;
    auto r2 = TJsonReaderFactory<>::Create(txt);
    if (!FJsonSerializer::Deserialize(r2, payload) || !payload.IsValid()) return nullptr;
    return payload;
}

UStaticMesh* MakeStaticBoxW6B(float hx, float hy, float hz) {
    UStaticMesh* sm = NewObject<UStaticMesh>();
    sm->GetRenderData()->LODResources.SetNum(1);
    auto& lod = sm->GetRenderData()->LODResources[0];
    std::vector<GpuVertex> gv;
    std::vector<uint32_t> gi;
    BuildBoxGpuMeshW6B(hx, hy, hz, 255, 255, 255, gv, gi);
    for (const auto& v : gv) {
        lod.Positions.Add(FVector3f(v.pos[0], v.pos[1], v.pos[2]));
        lod.Normals.Add(FVector3f(v.normal[0] / 32767.f, v.normal[1] / 32767.f, v.normal[2] / 32767.f));
        lod.UVs.Add(FVector2f(v.u, v.v));
    }
    for (uint32_t idx : gi) lod.Indices.Add(idx);
    FMeshSectionRange sec;
    sec.MaterialIndex = 0; sec.FirstIndex = 0; sec.IndexCount = static_cast<uint32>(gi.size());
    lod.Sections.Add(sec);
    lod.CachedVertexCount = static_cast<uint32>(gv.size());
    lod.CachedIndexCount = static_cast<uint32>(gi.size());
    return sm;
}

} // namespace

// ============================================================================
// 9. Wave 6 Track 5a: Multi-Material Seam-Stitched VioMeshlet LOD DAG
// ============================================================================
OOOVIO_TEST(Wave6_Track5_MultiMaterialSeamStitchedMeshletDag) {
    // Build a dense 3-material banded UV sphere (36 x 64 = 4,608 tris) with shared inter-material seams
    const int rings = 36;
    const int segs = 64;
    const float radius = 110.f;
    std::vector<GpuVertex> verts;
    std::vector<uint32_t> idx0, idx1, idx2;

    for (int r = 0; r <= rings; ++r) {
        const float phi = static_cast<float>(r) / static_cast<float>(rings) * 3.14159265f;
        const float sp = std::sin(phi), cp = std::cos(phi);
        for (int s = 0; s <= segs; ++s) {
            const float th = static_cast<float>(s) / static_cast<float>(segs) * 6.2831853f;
            const float nx = sp * std::cos(th), ny = sp * std::sin(th), nz = cp;
            GpuVertex gv{};
            gv.pos[0] = nx * radius; gv.pos[1] = ny * radius; gv.pos[2] = nz * radius;
            gv.u = static_cast<float>(s) / static_cast<float>(segs);
            gv.v = static_cast<float>(r) / static_cast<float>(rings);
            gv.normal[0] = PackSNorm16(nx); gv.normal[1] = PackSNorm16(ny); gv.normal[2] = PackSNorm16(nz);
            gv.color[0] = 240; gv.color[1] = 240; gv.color[2] = 240; gv.color[3] = 255;
            verts.push_back(gv);
        }
    }
    for (int r = 0; r < rings; ++r) {
        auto& dst = (r < rings / 3) ? idx0 : ((r < (2 * rings) / 3) ? idx1 : idx2);
        for (int s = 0; s < segs; ++s) {
            uint32_t a = static_cast<uint32_t>(r * (segs + 1) + s);
            uint32_t b = a + 1u;
            uint32_t c = static_cast<uint32_t>((r + 1) * (segs + 1) + s);
            uint32_t d = c + 1u;
            dst.push_back(a); dst.push_back(c); dst.push_back(b);
            dst.push_back(b); dst.push_back(c); dst.push_back(d);
        }
    }

    std::vector<uint32_t> all_idx;
    std::vector<VioMeshletMaterialSection> secs;
    secs.push_back({0u, 0u, static_cast<uint32_t>(idx0.size())});
    all_idx.insert(all_idx.end(), idx0.begin(), idx0.end());
    secs.push_back({1u, static_cast<uint32_t>(all_idx.size()), static_cast<uint32_t>(idx1.size())});
    all_idx.insert(all_idx.end(), idx1.begin(), idx1.end());
    secs.push_back({2u, static_cast<uint32_t>(all_idx.size()), static_cast<uint32_t>(idx2.size())});
    all_idx.insert(all_idx.end(), idx2.begin(), idx2.end());

    VioMeshletHierarchy hier = BuildMultiMaterialMeshletLodHierarchy(verts, all_idx, secs, 4u);
    CHECK(hier.lod_count >= 3u);
    CHECK_EQ(hier.material_section_count, 3u);
    CHECK(hier.seam_vertices_pinned > 60u);
    CHECK(!hier.gpu_mesh.meshlets.empty());

    // Verify ZERO seam vertex coordinate drift across ALL LOD levels!
    uint32_t max_lod_seen = 0u;
    float max_seam_drift = 0.0f;
    for (const auto& ml : hier.meshlets) {
        max_lod_seen = std::max(max_lod_seen, ml.lod_level);
    }
    CHECK(max_lod_seen >= 2u);
    for (size_t si = 0; si < hier.pinned_seam_vertex_indices.size(); ++si) {
        const uint32_t vi = hier.pinned_seam_vertex_indices[si];
        const FVector3f& orig = hier.seam_vertex_positions[si];
        const FVector3f& cur = hier.lod_positions[vi];
        const float d = std::sqrt((orig.X - cur.X) * (orig.X - cur.X) +
                                  (orig.Y - cur.Y) * (orig.Y - cur.Y) +
                                  (orig.Z - cur.Z) * (orig.Z - cur.Z));
        max_seam_drift = std::max(max_seam_drift, d);
    }
    CHECK(max_seam_drift < 1e-4f);
}

// ============================================================================
// 10. Wave 6 Track 5b: Sparse 3D Brick SDF + Leak-Free World-Space Radiance Cache + Visual Render
// ============================================================================
OOOVIO_TEST(Wave6_Track5_SparseSdfBrickGridAndLeakFreeRadianceCache) {
    // 100m x 100m x 20m sparse world with a thin dividing wall between a sunlit courtyard and a dark bunker
    std::vector<SdfPrimitiveInput> prims;

    SdfPrimitiveInput floor_p;
    floor_p.type = ESdfPrimitiveType::Box;
    floor_p.center = FVector(0.0, 0.0, -25.0);
    floor_p.half_extents = FVector(1200.0, 1200.0, 25.0);
    floor_p.albedo = FLinearColor(0.55f, 0.52f, 0.48f, 1.0f);
    prims.push_back(floor_p);

    // Thin dividing wall at X = 0
    SdfPrimitiveInput wall_p;
    wall_p.type = ESdfPrimitiveType::Box;
    wall_p.center = FVector(0.0, 0.0, 150.0);
    wall_p.half_extents = FVector(18.0, 500.0, 180.0);
    wall_p.albedo = FLinearColor(0.75f, 0.72f, 0.68f, 1.0f);
    prims.push_back(wall_p);

    // Bunker roof & side walls covering X < 0 (dark side)
    SdfPrimitiveInput roof_p;
    roof_p.type = ESdfPrimitiveType::Box;
    roof_p.center = FVector(-250.0, 0.0, 320.0);
    roof_p.half_extents = FVector(260.0, 500.0, 20.0);
    roof_p.albedo = FLinearColor(0.15f, 0.15f, 0.18f, 1.0f);
    prims.push_back(roof_p);

    // Distant landmark at +4800cm so the dense bounding box spans ~100m
    SdfPrimitiveInput landmark;
    landmark.type = ESdfPrimitiveType::Sphere;
    landmark.center = FVector(4800.0, 4800.0, 1200.0);
    landmark.half_extents = FVector(120.0, 120.0, 120.0);
    landmark.albedo = FLinearColor(0.85f, 0.35f, 0.20f, 1.0f);
    prims.push_back(landmark);

    FVioSparseSdfBrickGrid sdf;
    sdf.BuildFromScene(prims, 30.0f, 150.0f);
    CHECK(sdf.IsBuilt());
    CHECK(sdf.ActiveBrickCount() > 10u);
    CHECK(sdf.MemoryBytes() < sdf.DenseEquivalentBytes());
    CHECK(sdf.CompressionRatio() >= 10.0f);

    // SphereTrace against dividing wall
    float hit_t = 0.0f;
    FVector hit_n = FVector::ZeroVector;
    CHECK(sdf.SphereTrace(FVector(200.0, 0.0, 120.0), FVector(-1.0, 0.0, 0.0), 600.0f, hit_t, hit_n));
    CHECK(hit_t > 140.0f && hit_t < 220.0f);

    // Leak-free World-Space Radiance Cache: lit probe on +X side of wall vs dark probe on -X side!
    FVioRadianceCache rc(45.0f);
    FLinearColor zero_l1[3] = {FLinearColor(0,0,0,1), FLinearColor(0,0,0,1), FLinearColor(0,0,0,1)};
    rc.InsertOrUpdateProbe(FVector(42.0, 0.0, 120.0), FVector(1.0, 0.0, 0.0),
                           FLinearColor(2.4f, 1.8f, 0.6f, 1.0f), zero_l1, 1u, 1.0f);
    rc.InsertOrUpdateProbe(FVector(-42.0, 0.0, 120.0), FVector(-1.0, 0.0, 0.0),
                           FLinearColor(0.02f, 0.03f, 0.05f, 1.0f), zero_l1, 1u, 1.0f);

    FLinearColor lit_q = rc.QueryIrradiance(FVector(45.0, 0.0, 120.0), FVector(1.0, 0.0, 0.0), &sdf);
    FLinearColor dark_q = rc.QueryIrradiance(FVector(-45.0, 0.0, 120.0), FVector(-1.0, 0.0, 0.0), &sdf);
    CHECK(lit_q.R > 1.5f);
    CHECK(dark_q.R < 0.15f); // zero light leak across the thin wall!

    // Render 960x540 Metal 3 showcase of multi-material seam-stitched VioMeshlet sphere + GI room!
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave6_Track5_SparseSdfBrickGridAndLeakFreeRadianceCache");
    auto dev = ooovio_test::CreatePlatformTestRHIDevice();
    CHECK(dev != nullptr);
    CHECK(dev->Initialize(960, 540, true, nullptr));

    // Build 3-material meshlet sphere and upload per-slot to Metal 3 mesh shader!
    const int rings = 30, segs = 48;
    std::vector<GpuVertex> sv;
    std::vector<uint32_t> s0, s1, s2;
    for (int r = 0; r <= rings; ++r) {
        float phi = static_cast<float>(r) / rings * 3.14159265f;
        for (int s = 0; s <= segs; ++s) {
            float th = static_cast<float>(s) / segs * 6.2831853f;
            float nx = std::sin(phi) * std::cos(th), ny = std::sin(phi) * std::sin(th), nz = std::cos(phi);
            GpuVertex gv{};
            gv.pos[0] = nx * 95.f; gv.pos[1] = ny * 95.f; gv.pos[2] = nz * 95.f;
            gv.u = static_cast<float>(s) / segs; gv.v = static_cast<float>(r) / rings;
            gv.normal[0] = PackSNorm16(nx); gv.normal[1] = PackSNorm16(ny); gv.normal[2] = PackSNorm16(nz);
            gv.color[0] = gv.color[1] = gv.color[2] = gv.color[3] = 255u;
            sv.push_back(gv);
        }
    }
    for (int r = 0; r < rings; ++r) {
        auto& dst = (r < 10) ? s0 : ((r < 20) ? s1 : s2);
        for (int s = 0; s < segs; ++s) {
            uint32_t a = static_cast<uint32_t>(r * (segs + 1) + s), b = a + 1u;
            uint32_t c = static_cast<uint32_t>((r + 1) * (segs + 1) + s), d = c + 1u;
            dst.push_back(a); dst.push_back(c); dst.push_back(b);
            dst.push_back(b); dst.push_back(c); dst.push_back(d);
        }
    }
    std::vector<uint32_t> all_i;
    std::vector<VioMeshletMaterialSection> msects;
    msects.push_back({0u, 0u, static_cast<uint32_t>(s0.size())}); all_i.insert(all_i.end(), s0.begin(), s0.end());
    msects.push_back({1u, static_cast<uint32_t>(all_i.size()), static_cast<uint32_t>(s1.size())}); all_i.insert(all_i.end(), s1.begin(), s1.end());
    msects.push_back({2u, static_cast<uint32_t>(all_i.size()), static_cast<uint32_t>(s2.size())}); all_i.insert(all_i.end(), s2.begin(), s2.end());
    VioMeshletHierarchy hier = BuildMultiMaterialMeshletLodHierarchy(sv, all_i, msects, 4u);

    std::vector<GpuVertex> fv, wv;
    std::vector<uint32_t> fi, wi;
    BuildBoxGpuMeshW6B(700.f, 700.f, 15.f, 175, 170, 162, fv, fi);
    BuildBoxGpuMeshW6B(18.f, 380.f, 160.f, 215, 208, 198, wv, wi);
    Uuid7 fl_id = Uuid7::New(), wl_id = Uuid7::New();
    dev->UploadStaticMesh(fl_id, fv.data(), static_cast<uint32_t>(fv.size()), fi.data(), static_cast<uint32_t>(fi.size()), 1u);
    dev->UploadStaticMesh(wl_id, wv.data(), static_cast<uint32_t>(wv.size()), wi.data(), static_cast<uint32_t>(wi.size()), 1u);

    std::vector<RenderDrawItem> draws;
    RenderDrawItem fl{};
    fl.mesh_id = fl_id; fl.vertex_count = static_cast<uint32_t>(fv.size()); fl.index_count = static_cast<uint32_t>(fi.size());
    fl.uniforms.model = MakeTranslateScaleW6B(FVector(0, 0, -15));
    fl.uniforms.base_color[0] = 0.68f; fl.uniforms.base_color[1] = 0.65f; fl.uniforms.base_color[2] = 0.60f; fl.uniforms.base_color[3] = 1.f;
    fl.uniforms.material_params[0] = 0.72f;
    draws.push_back(fl);

    RenderDrawItem wl{};
    wl.mesh_id = wl_id; wl.vertex_count = static_cast<uint32_t>(wv.size()); wl.index_count = static_cast<uint32_t>(wi.size());
    wl.uniforms.model = MakeTranslateScaleW6B(FVector(165.0, 0.0, 160.0));
    wl.uniforms.base_color[0] = 0.85f; wl.uniforms.base_color[1] = 0.82f; wl.uniforms.base_color[2] = 0.78f; wl.uniforms.base_color[3] = 1.f;
    wl.uniforms.material_params[0] = 0.65f;
    draws.push_back(wl);

    const float slot_cols[3][4] = {{0.88f, 0.24f, 0.16f, 0.25f}, {0.95f, 0.78f, 0.22f, 0.18f}, {0.18f, 0.56f, 0.90f, 0.30f}};
    for (uint32_t slot = 0; slot < 3u; ++slot) {
        FVioMeshletMesh sub;
        sub.lod_positions = hier.gpu_mesh.lod_positions;
        sub.lod_normals = hier.gpu_mesh.lod_normals;
        sub.lod_uvs = hier.gpu_mesh.lod_uvs;
        sub.lod_colors = hier.gpu_mesh.lod_colors;
        sub.meshlet_vertices = hier.gpu_mesh.meshlet_vertices;
        sub.meshlet_triangles = hier.gpu_mesh.meshlet_triangles;
        sub.lod_count = hier.lod_count;
        for (const auto& m : hier.gpu_mesh.meshlets) if (m.material_index == slot) sub.meshlets.push_back(m);
        Uuid7 sk = Uuid7::New();
        CHECK(dev->UploadMeshletMesh(sk, sub));
        RenderDrawItem md{};
        md.mesh_id = sk; md.vertex_count = static_cast<uint32_t>(sv.size()); md.index_count = static_cast<uint32_t>(all_i.size() / 3u);
        md.uniforms.model = MakeTranslateScaleW6B(FVector(-60.0, 0.0, 105.0));
        md.uniforms.base_color[0] = slot_cols[slot][0]; md.uniforms.base_color[1] = slot_cols[slot][1];
        md.uniforms.base_color[2] = slot_cols[slot][2]; md.uniforms.base_color[3] = 1.0f;
        md.uniforms.material_params[0] = slot_cols[slot][3]; md.uniforms.material_params[1] = (slot == 1u) ? 0.85f : 0.15f;
        md.use_meshlet_shader = true;
        md.cast_shadow = false;
        draws.push_back(md);
    }

    GpuFrameConstants fc{};
    const FVector eye(-440.0, -340.0, 210.0), tgt(0.0, 0.0, 105.0);
    const FVector sun_dir = FVector(-0.45, -0.35, 0.82).GetSafeNormal();
    fc.view_proj = MulMat4W6B(MakePerspW6B(50.f, 960.f / 540.f, 5.f, 50000.f), MakeLookAtW6B(eye, tgt));
    fc.prev_view_proj = fc.view_proj;
    fc.inv_view_proj = InvertMat4(fc.view_proj);
    fc.camera_pos[0] = static_cast<float>(eye.X); fc.camera_pos[1] = static_cast<float>(eye.Y); fc.camera_pos[2] = static_cast<float>(eye.Z);
    fc.sun_dir[0] = static_cast<float>(sun_dir.X); fc.sun_dir[1] = static_cast<float>(sun_dir.Y); fc.sun_dir[2] = static_cast<float>(sun_dir.Z); fc.sun_dir[3] = 3.5f;
    fc.sun_color[0] = 1.0f; fc.sun_color[1] = 0.96f; fc.sun_color[2] = 0.88f; fc.sun_color[3] = 1.4f;
    fc.sky_color[0] = 0.56f; fc.sky_color[1] = 0.76f; fc.sky_color[2] = 0.98f;
    fc.scene_tint[0] = fc.scene_tint[1] = fc.scene_tint[2] = fc.scene_tint[3] = 1.0f;
    fc.jitter_params[3] = static_cast<float>(1u | 2u | 4u);
    fc.shadow_params[0] = 1.0f; fc.shadow_params[1] = 0.001f; fc.shadow_params[2] = 1.0f / 2048.f;
    fc.cascade_splits[0] = 1500.f; fc.cascade_splits[1] = 4000.f; fc.cascade_splits[2] = 12000.f;
    fc.cascade_view_proj[0] = MakeOrthoLightW6B(sun_dir, tgt, 1500.f, 50.f, 15000.f);
    fc.cascade_view_proj[1] = MakeOrthoLightW6B(sun_dir, tgt, 4000.f, 50.f, 20000.f);
    fc.cascade_view_proj[2] = MakeOrthoLightW6B(sun_dir, tgt, 12000.f, 50.f, 40000.f);

    CHECK(dev->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));
    const std::string png_out = std::string(kWave6ArtifactDir2) + "/wave6_track5_meshlet_dag_and_sparse_gi.png";
    CHECK(dev->SaveLastFramePNG(png_out));
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 15000u);
    dev->Shutdown();
}

// ============================================================================
// 11. Wave 6 Track 6a & 6b: Featherstone 6D ABA + XPBD Neo-Hookean Tet Soft Body
// ============================================================================
OOOVIO_TEST(Wave6_Track6_FeatherstoneAbaAndXpbdTetSoftBody) {
    // 1. 3-link 100:1 mass-ratio Featherstone ABA pendulum (100 kg -> 10 kg -> 1 kg)
    FVioFeatherstoneChain chain;
    chain.root_transform = FTransform(FQuat::Identity, FVector(0.0, 0.0, 400.0), FVector::OneVector);
    const double masses[3] = {100.0, 10.0, 1.0};
    for (int i = 0; i < 3; ++i) {
        FVioArticulatedLink lk;
        lk.parent_index = i - 1;
        lk.mass = masses[i];
        const double L = 60.0;
        const double I = (1.0 / 12.0) * lk.mass * L * L;
        lk.inertia_diag = FVector(I, I, I * 0.25);
        lk.parent_to_joint = (i == 0) ? FVector::ZeroVector : FVector(0.0, 0.0, -L);
        lk.joint_to_com = FVector(0.0, 0.0, -0.5 * L);
        lk.joint_axis = FVector(0.0, 1.0, 0.0);
        lk.q = (i == 0) ? 0.65 : 0.2;
        lk.q_min = -100.0;
        lk.q_max = 100.0;
        lk.damping = 0.0; // undamped energy check
        chain.AddLink(lk);
    }
    chain.UpdateForwardKinematics();
    const double e0 = chain.ComputeTotalEnergy();
    double max_drift = 0.0;
    double max_rel_e_err = 0.0;
    for (int s = 0; s < 120; ++s) {
        chain.Step(1.0 / 60.0, 4);
        max_drift = std::max(max_drift, chain.ComputeJointDriftCm());
        const double e = chain.ComputeTotalEnergy();
        max_rel_e_err = std::max(max_rel_e_err, std::fabs(e - e0) / std::max(1.0, std::fabs(e0)));
    }
    CHECK(max_drift < 1e-4);
    CHECK(max_rel_e_err < 1e-3);

    // 2. XPBD Neo-Hookean Tetrahedral FEM Soft Body drop + volume preservation + inversion recovery
    FVioTetSoftBody sb;
    sb.CreateBoxLattice(FVector(0.0, 0.0, 120.0), FVector(35.0, 35.0, 35.0), 2, 2, 2, 10.0, 2.5e5, 0.38);
    sb.SetFloor(0.0, 0.5, 0.25, true);
    CHECK(sb.TetCount() == 40u);
    CHECK(sb.RestVolume() > 100000.0);
    for (int s = 0; s < 60; ++s) sb.Step(1.0 / 60.0, 6, 4);
    const double v_ratio = sb.ComputeTotalVolume() / sb.RestVolume();
    CHECK(v_ratio > 0.85 && v_ratio < 1.15);
    double min_z = 1e9;
    for (const auto& p : sb.Positions()) min_z = std::min(min_z, p.Z);
    CHECK(min_z >= -0.5);

    std::vector<GpuVertex> sv;
    std::vector<uint32_t> si;
    sb.BuildSurfaceMesh(sv, si);
    CHECK(sv.size() >= 24u && si.size() >= 144u);
}

// ============================================================================
// 12. Wave 6 Track 6c: 4-Wheel Pacejka Vehicle Physics & 3-Physics Showcase Render
// ============================================================================
OOOVIO_TEST(Wave6_Track6_PacejkaVehiclePhysicsAndSceneRender) {
    FVioVehicleSim veh;
    veh.pos = FVector(0.0, 0.0, 72.0);
    veh.SetHeightFunction([](double, double) { return 0.0; });

    // Settle on flat ground
    veh.SetControls(0.0, 0.0, 0.0, false);
    for (int s = 0; s < 40; ++s) veh.Step(1.0 / 60.0, 4);
    int grounded = 0;
    for (const auto& w : veh.WheelStates()) if (w.grounded) ++grounded;
    CHECK_EQ(grounded, 4);

    // Full-throttle launch (4s) -> > 60 km/h and upshifts past gear 1
    veh.SetControls(1.0, 0.0, 0.0, false);
    bool tcs_triggered = false;
    for (int s = 0; s < 240; ++s) {
        veh.Step(1.0 / 60.0, 4);
        for (const auto& w : veh.WheelStates()) if (w.tcs_active) tcs_triggered = true;
    }
    const double peak_kmh = veh.ForwardSpeedKmh();
    CHECK(peak_kmh > 60.0);
    CHECK(veh.CurrentGear() >= 2);
    CHECK(tcs_triggered);

    // Ackermann steering right turn -> inner wheel FR steers tighter than outer wheel FL
    veh.SetControls(0.3, 0.0, 0.85, false);
    veh.Step(1.0 / 60.0, 4);
    CHECK(std::fabs(veh.WheelStates()[FVioVehicleSim::FR].steer_angle) >
          std::fabs(veh.WheelStates()[FVioVehicleSim::FL].steer_angle));

    // Hard brake -> decelerates with ABS active
    veh.SetControls(0.0, 1.0, 0.0, false);
    bool abs_triggered = false;
    for (int s = 0; s < 90; ++s) {
        veh.Step(1.0 / 60.0, 4);
        for (const auto& w : veh.WheelStates()) if (w.abs_active) abs_triggered = true;
    }
    CHECK(veh.ForwardSpeedKmh() < peak_kmh * 0.65);
    CHECK(abs_triggered);

    // Render 960x540 Metal 3 showcase of Vehicle + Deformed SoftBody + Featherstone Chain!
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave6_Track6_PacejkaVehiclePhysicsAndSceneRender");
    auto dev = ooovio_test::CreatePlatformTestRHIDevice();
    CHECK(dev != nullptr);
    CHECK(dev->Initialize(960, 540, true, nullptr));

    FVioTetSoftBody sb;
    sb.CreateBoxLattice(FVector(0.0, 210.0, 70.0), FVector(45.0, 45.0, 45.0), 3, 3, 3, 14.0, 1.2e5, 0.36);
    sb.SetFloor(0.0, 0.5, 0.25, true);
    sb.ApplyVelocityImpulse(FVector(0.0, 0.0, -320.0));
    for (int s = 0; s < 22; ++s) sb.Step(1.0 / 60.0, 6, 4);
    std::vector<GpuVertex> sb_v;
    std::vector<uint32_t> sb_i;
    sb.BuildSurfaceMesh(sb_v, sb_i);

    FVioFeatherstoneChain ch;
    ch.root_transform = FTransform(FQuat::Identity, FVector(0.0, -210.0, 260.0), FVector::OneVector);
    for (int i = 0; i < 3; ++i) {
        FVioArticulatedLink lk;
        lk.parent_index = i - 1; lk.mass = (i == 0 ? 40.0 : (i == 1 ? 8.0 : 1.0));
        lk.inertia_diag = FVector(300.0 * lk.mass, 300.0 * lk.mass, 80.0 * lk.mass);
        lk.parent_to_joint = (i == 0) ? FVector::ZeroVector : FVector(0.0, 0.0, -65.0);
        lk.joint_to_com = FVector(0.0, 0.0, -32.5);
        lk.joint_axis = FVector(0.0, 1.0, 0.0);
        lk.q = (i == 0) ? 0.55 : 0.35;
        ch.AddLink(lk);
    }
    for (int s = 0; s < 25; ++s) ch.Step(1.0 / 60.0, 4);

    std::vector<GpuVertex> gv, cv, wv, lv;
    std::vector<uint32_t> gi, ci, wi, li;
    BuildBoxGpuMeshW6B(900.f, 900.f, 12.f, 120, 128, 136, gv, gi);
    BuildBoxGpuMeshW6B(210.f, 92.f, 38.f, 215, 45, 42, cv, ci);
    BuildBoxGpuMeshW6B(34.f, 16.f, 34.f, 36, 38, 42, wv, wi);
    BuildBoxGpuMeshW6B(12.f, 12.f, 32.f, 235, 190, 48, lv, li);

    Uuid7 g_id = Uuid7::New(), c_id = Uuid7::New(), w_id = Uuid7::New(), l_id = Uuid7::New(), s_id = Uuid7::New();
    dev->UploadStaticMesh(g_id, gv.data(), static_cast<uint32_t>(gv.size()), gi.data(), static_cast<uint32_t>(gi.size()), 1u);
    dev->UploadStaticMesh(c_id, cv.data(), static_cast<uint32_t>(cv.size()), ci.data(), static_cast<uint32_t>(ci.size()), 1u);
    dev->UploadStaticMesh(w_id, wv.data(), static_cast<uint32_t>(wv.size()), wi.data(), static_cast<uint32_t>(wi.size()), 1u);
    dev->UploadStaticMesh(l_id, lv.data(), static_cast<uint32_t>(lv.size()), li.data(), static_cast<uint32_t>(li.size()), 1u);
    dev->UploadStaticMesh(s_id, sb_v.data(), static_cast<uint32_t>(sb_v.size()), sb_i.data(), static_cast<uint32_t>(sb_i.size()), 1u);

    std::vector<RenderDrawItem> draws;
    auto pushDraw = [&](Uuid7 id, uint32_t vc, uint32_t ic, const FTransform& xf, float r, float g, float b, float rough, float met) {
        RenderDrawItem d{};
        d.mesh_id = id; d.vertex_count = vc; d.index_count = ic;
        d.uniforms.model = MakeModelMatrix(xf);
        d.uniforms.base_color[0] = r; d.uniforms.base_color[1] = g; d.uniforms.base_color[2] = b; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = rough; d.uniforms.material_params[1] = met;
        draws.push_back(d);
    };
    pushDraw(g_id, static_cast<uint32_t>(gv.size()), static_cast<uint32_t>(gi.size()), FTransform(FQuat::Identity, FVector(0, 0, -12), FVector::OneVector), 0.45f, 0.48f, 0.52f, 0.78f, 0.0f);
    // Vehicle chassis & 4 wheels centered at origin for showcase
    FVector v_off = veh.pos; v_off.Z = 0.0;
    FTransform cxf(veh.rot, veh.pos - v_off, FVector::OneVector);
    pushDraw(c_id, static_cast<uint32_t>(cv.size()), static_cast<uint32_t>(ci.size()), cxf, 0.86f, 0.16f, 0.14f, 0.24f, 0.65f);
    for (const auto& wh : veh.WheelStates()) {
        FTransform wxf(veh.rot * FRotator(0.0, wh.steer_angle * 57.2958, 0.0).Quaternion(), wh.world_center - v_off, FVector::OneVector);
        pushDraw(w_id, static_cast<uint32_t>(wv.size()), static_cast<uint32_t>(wi.size()), wxf, 0.12f, 0.13f, 0.15f, 0.85f, 0.05f);
    }
    // Deformed softbody
    pushDraw(s_id, static_cast<uint32_t>(sb_v.size()), static_cast<uint32_t>(sb_i.size()), FTransform::Identity, 0.20f, 0.82f, 0.58f, 0.35f, 0.05f);
    // Featherstone 3 links
    for (size_t i = 0; i < ch.LinkCount(); ++i) {
        pushDraw(l_id, static_cast<uint32_t>(lv.size()), static_cast<uint32_t>(li.size()), ch.GetLinkWorldTransform(i), 0.95f, 0.76f, 0.18f, 0.28f, 0.80f);
    }

    GpuFrameConstants fc{};
    const FVector eye(-560.0, -420.0, 260.0), tgt(0.0, 0.0, 90.0);
    const FVector sun_dir = FVector(0.55, 0.30, 0.78).GetSafeNormal();
    fc.view_proj = MulMat4W6B(MakePerspW6B(52.f, 960.f / 540.f, 5.f, 50000.f), MakeLookAtW6B(eye, tgt));
    fc.prev_view_proj = fc.view_proj;
    fc.inv_view_proj = InvertMat4(fc.view_proj);
    fc.camera_pos[0] = static_cast<float>(eye.X); fc.camera_pos[1] = static_cast<float>(eye.Y); fc.camera_pos[2] = static_cast<float>(eye.Z);
    fc.sun_dir[0] = static_cast<float>(sun_dir.X); fc.sun_dir[1] = static_cast<float>(sun_dir.Y); fc.sun_dir[2] = static_cast<float>(sun_dir.Z); fc.sun_dir[3] = 3.5f;
    fc.sun_color[0] = 1.0f; fc.sun_color[1] = 0.96f; fc.sun_color[2] = 0.88f; fc.sun_color[3] = 1.4f;
    fc.sky_color[0] = 0.54f; fc.sky_color[1] = 0.74f; fc.sky_color[2] = 0.98f;
    fc.scene_tint[0] = fc.scene_tint[1] = fc.scene_tint[2] = fc.scene_tint[3] = 1.0f;
    fc.jitter_params[3] = static_cast<float>(1u | 2u | 4u);
    fc.shadow_params[0] = 1.0f; fc.shadow_params[1] = 0.001f; fc.shadow_params[2] = 1.0f / 2048.f;
    fc.cascade_splits[0] = 1500.f; fc.cascade_splits[1] = 4000.f; fc.cascade_splits[2] = 12000.f;
    fc.cascade_view_proj[0] = MakeOrthoLightW6B(sun_dir, tgt, 1500.f, 50.f, 15000.f);
    fc.cascade_view_proj[1] = MakeOrthoLightW6B(sun_dir, tgt, 4000.f, 50.f, 20000.f);
    fc.cascade_view_proj[2] = MakeOrthoLightW6B(sun_dir, tgt, 12000.f, 50.f, 40000.f);

    CHECK(dev->RenderFrameAAA(fc, {}, draws, {}, {}, nullptr));
    const std::string png_out = std::string(kWave6ArtifactDir2) + "/wave6_track6_featherstone_fem_vehicle.png";
    CHECK(dev->SaveLastFramePNG(png_out));
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 15000u);
    dev->Shutdown();
}

// ============================================================================
// 13. Wave 6 Track 7a & 7b: OpenUSD UsdSkel + Layer Composition (subLayers, references, over)
// ============================================================================
OOOVIO_TEST(Wave6_Track7_UsdSkelExportImportAndLayerComposition) {
    fs::path tmp = fs::temp_directory_path() / ("ooovio_w6_usd_" + Uuid7::New().ToString().substr(0, 8));
    fs::create_directories(tmp);

    // 1. Build a 3-bone animated USkeletalMesh + UAnimSequence and round-trip via both .usda and .usdc!
    USkeletalMesh* skm = NewObject<USkeletalMesh>(nullptr, TEXT("W6Hero"));
    auto& ref = skm->RefSkeleton;
    ref.RefBoneInfo.Add({FName(TEXT("Root")), -1});
    ref.RefBonePose.Add(FTransform::Identity);
    ref.RefBoneInfo.Add({FName(TEXT("Spine")), 0});
    ref.RefBonePose.Add(FTransform(FQuat::Identity, FVector(0, 0, 50), FVector::OneVector));
    ref.RefBoneInfo.Add({FName(TEXT("Head")), 1});
    ref.RefBonePose.Add(FTransform(FQuat::Identity, FVector(0, 0, 40), FVector::OneVector));

    std::vector<GpuVertex> bv;
    std::vector<uint32_t> bi;
    BuildBoxGpuMeshW6B(25.f, 25.f, 60.f, 220, 180, 140, bv, bi);
    for (const auto& v : bv) {
        skm->BasePositions.Add(FVector3f(v.pos[0], v.pos[1], v.pos[2] + 60.f));
        skm->BaseNormals.Add(FVector3f(v.normal[0] / 32767.f, v.normal[1] / 32767.f, v.normal[2] / 32767.f));
        skm->BaseUVs.Add(FVector2f(v.u, v.v));
        skm->BaseColors.Add(FColor(v.color[0], v.color[1], v.color[2], 255));
        FSkinVertexInfluence inf{};
        inf.BoneIndices[0] = (v.pos[2] > 20.f) ? 2u : ((v.pos[2] > -20.f) ? 1u : 0u);
        inf.BoneWeights[0] = 255u;
        skm->SkinInfluences.Add(inf);
    }
    for (uint32_t idx : bi) skm->Indices.Add(idx);
    skm->CachedVertexCount = static_cast<uint32>(bv.size());
    skm->CachedIndexCount = static_cast<uint32>(bi.size());

    UAnimSequence* anim = NewObject<UAnimSequence>(nullptr, TEXT("W6WaveAnim"));
    anim->SequenceLength = 1.0f;
    for (int b = 0; b < 3; ++b) {
        FRawAnimSequenceTrack tr;
        tr.BoneName = ref.GetBoneName(b);
        for (int k = 0; k < 4; ++k) {
            tr.PosKeys.Add(FVector(0.0, 0.0, b == 0 ? 0.0 : (b == 1 ? 50.0 : 40.0)));
            tr.RotKeys.Add(FRotator(0.0, k * 15.0 * b, 0.0).Quaternion());
            tr.ScaleKeys.Add(FVector(1.0, 1.0, 1.0));
        }
        anim->BoneTracks.Add(tr);
    }

    const std::string skel_usda = (tmp / "hero.usda").string();
    const std::string skel_usdc = (tmp / "hero.usdc").string();
    std::string err;
    CHECK(ExportSkeletalMeshToUsd(skm, anim, skel_usda, &err));
    CHECK(ExportSkeletalMeshToUsd(skm, anim, skel_usdc, &err));
    CHECK(IsUsdCrateFile(skel_usdc));

    FUsdSkelImportResult r_a = ImportUsdSkelFile(skel_usda);
    CHECK(r_a.ok);
    CHECK_EQ(r_a.bone_count, 3u);
    CHECK_EQ(r_a.vertex_count, static_cast<uint32_t>(bv.size()));
    CHECK(r_a.keyframe_count >= 4u);

    FUsdSkelImportResult r_c = ImportUsdSkelFile(skel_usdc);
    CHECK(r_c.ok);
    CHECK_EQ(r_c.bone_count, 3u);
    CHECK_EQ(r_c.vertex_count, static_cast<uint32_t>(bv.size()));
    CHECK(r_c.keyframe_count >= 4u);

    // 2. USD Layer Composition: subLayers + prepend references + sparse over transform override!
    {
        std::ofstream f(tmp / "prop.usda");
        f << "#usda 1.0\n(\n    upAxis = \"Z\"\n    metersPerUnit = 0.01\n)\n"
          << "def Xform \"PropRoot\" {\n"
          << "    def Mesh \"Crate\" {\n"
          << "        int[] faceVertexCounts = [3, 3]\n"
          << "        int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]\n"
          << "        point3f[] points = [(-50, -50, 0), (50, -50, 0), (50, 50, 0), (-50, 50, 0)]\n"
          << "    }\n}\n";
    }
    {
        std::ofstream f(tmp / "base_layer.usda");
        f << "#usda 1.0\n(\n    upAxis = \"Z\"\n)\n"
          << "def Xform \"World\" {\n"
          << "    def Xform \"RefCrate\" (\n        prepend references = @./prop.usda@\n    ) {\n"
          << "        double3 xformOp:translate = (10, 20, 30)\n"
          << "    }\n}\n";
    }
    {
        std::ofstream f(tmp / "root_composed.usda");
        f << "#usda 1.0\n(\n    upAxis = \"Z\"\n    subLayers = [\n        @./base_layer.usda@\n    ]\n)\n"
          << "over \"World\" {\n"
          << "    over \"RefCrate\" {\n"
          << "        double3 xformOp:translate = (250, 120, 45)\n"
          << "    }\n}\n";
    }

    UWorld* w = NewObject<UWorld>(nullptr, TEXT("ComposedUsdWorld"));
    FUsdImportResult imp{};
    FUsdCompositionStats comp{};
    CHECK(ImportUsdStageComposed(w, (tmp / "root_composed.usda").string(), &imp, &comp));
    CHECK(imp.ok);
    CHECK(comp.sublayers_resolved >= 1u);
    CHECK(comp.references_resolved >= 1u);
    CHECK(comp.overrides_applied >= 1u);
    CHECK(imp.actors_spawned >= 1u);
    bool found_overridden = false;
    for (AActor* a : imp.spawned_actors) {
        if (!a) continue;
        FVector loc = a->GetActorLocation();
        if (std::fabs(loc.X - 250.0) < 5.0 && std::fabs(loc.Y - 120.0) < 5.0 && std::fabs(loc.Z - 45.0) < 5.0) {
            found_overridden = true;
        }
    }
    CHECK(found_overridden);

    std::error_code ec;
    fs::remove_all(tmp, ec);
}

// ============================================================================
// 14. Wave 6 Track 7c: OpenUSD Binary Crate (.usdc) Full World Round-Trip + Render
// ============================================================================
OOOVIO_TEST(Wave6_Track7_UsdBinaryCrateRoundTripAndRender) {
    fs::path tmp = fs::temp_directory_path() / ("ooovio_w6_crate_" + Uuid7::New().ToString().substr(0, 8));
    fs::create_directories(tmp);

    // Build a multi-actor world (floor + 3 colored pillars + sun + camera)
    UWorld* src = NewObject<UWorld>(nullptr, TEXT("UsdCrateSrc"));
    auto spawnBox = [&](const char* name, FVector loc, FVector he, FLinearColor col, float rough, float met) {
        AActor* a = src->SpawnActor<AActor>(FTransform(FQuat::Identity, loc, FVector::OneVector));
        a->NamePrivate = FName(name);
        auto* smc = NewObject<UStaticMeshComponent>(a);
        smc->SetStaticMesh(MakeStaticBoxW6B(static_cast<float>(he.X), static_cast<float>(he.Y), static_cast<float>(he.Z)));
        auto* mid = UMaterialInstanceDynamic::Create(nullptr, smc);
        mid->SetVectorParameterValue(FName(TEXT("BaseColor")), col);
        mid->SetScalarParameterValue(FName(TEXT("Roughness")), rough);
        mid->SetScalarParameterValue(FName(TEXT("Metallic")), met);
        smc->SetMaterial(0, mid);
        a->OwnedComponents.Add(smc);
        a->SetRootComponent(smc);
        a->SetActorLocation(loc);
        src->RegisterSceneComponent(smc);
    };
    spawnBox("Floor",   FVector(0, 0, -15),    FVector(700, 700, 15), FLinearColor(0.55f, 0.58f, 0.62f, 1.f), 0.75f, 0.0f);
    spawnBox("PillarA", FVector(-150, 0, 90),  FVector(45, 45, 90),   FLinearColor(0.90f, 0.25f, 0.18f, 1.f), 0.30f, 0.1f);
    spawnBox("PillarB", FVector(0, 40, 115),   FVector(45, 45, 115),  FLinearColor(0.22f, 0.78f, 0.42f, 1.f), 0.22f, 0.8f);
    spawnBox("PillarC", FVector(150, -20, 75), FVector(45, 45, 75),   FLinearColor(0.25f, 0.50f, 0.92f, 1.f), 0.35f, 0.2f);

    AActor* sun_a = src->SpawnActor<AActor>(FTransform(FRotator(-48.0, 32.0, 0.0).Quaternion(), FVector(0, 0, 500), FVector::OneVector));
    auto* dl = NewObject<UDirectionalLightComponent>(sun_a);
    dl->Intensity = 3.6f; dl->LightColor = FLinearColor(1.0f, 0.95f, 0.86f, 1.f);
    sun_a->OwnedComponents.Add(dl);
    sun_a->SetRootComponent(dl);
    sun_a->SetActorRotation(FRotator(-48.0, 35.0, 0.0));
    src->RegisterSceneComponent(dl);

    const std::string usda_p = (tmp / "scene.usda").string();
    const std::string usdc_p = (tmp / "scene.usdc").string();
    FUsdExportResult res_a{}, res_c{};
    CHECK(ExportWorldToUsda(src, usda_p, &res_a));
    CHECK(ExportWorldToUsdCrate(src, usdc_p, &res_c));
    CHECK(res_c.ok && res_c.static_mesh_count >= 4u);
    CHECK(IsUsdCrateFile(usdc_p));
    CHECK(fs::file_size(usdc_p) > 88u);

    // Import .usdc into a brand-new UWorld and render with Renderer!
    UWorld* dst = NewObject<UWorld>(nullptr, TEXT("UsdCrateDst"));
    FUsdImportResult imp{};
    CHECK(ImportUsdCrateIntoWorld(dst, usdc_p, &imp));
    CHECK(imp.ok && imp.static_meshes_imported >= 4u && imp.actors_spawned >= 4u);

    // Setup camera + skylight and render round-tripped .usdc world
    auto* sky_a = dst->SpawnActor<AActor>(FTransform::Identity);
    auto* sky_c = NewObject<USkyLightComponent>(sky_a);
    sky_c->Intensity = 1.4f; sky_c->LightColor = FLinearColor(0.62f, 0.80f, 1.0f, 1.f);
    sky_a->SetRootComponent(sky_c); dst->RegisterSceneComponent(sky_c);

    auto* pc = dst->SpawnActor<APlayerController>(FTransform::Identity);
    dst->FirstPlayerController = pc;
    FVector eye(-460.0, -340.0, 210.0), tgt(0.0, 0.0, 85.0);
    FRotator look = (tgt - eye).GetSafeNormal().Rotation();
    auto* cam = dst->SpawnActor<ACameraActor>(FTransform(look.Quaternion(), eye, FVector::OneVector));
    cam->GetCameraComponent()->FieldOfView = 55.f;
    pc->SetViewTarget(cam);

    if (ooovio_test::HasLivePlatformGpu()) {
        Renderer ren;
        CHECK(ren.Initialize(960, 540, true, nullptr, ooovio_test::PlatformTestBackendPref()));
        FrameMetrics fm{};
        CHECK(ren.RenderWorld(dst, nullptr, nullptr, fm));
        CHECK(fm.draw_calls >= 4u);
        const std::string png_out = std::string(kWave6ArtifactDir2) + "/wave6_track7_usd_skel_crate_roundtrip.png";
        CHECK(ren.SaveScreenshotPNG(png_out));
        CHECK(fs::exists(png_out) && fs::file_size(png_out) > 12000u);
        ren.Shutdown();
    } else if (ooovio_test::RequireLiveGpu()) {
        CHECK(false);
    }

    std::error_code ec;
    fs::remove_all(tmp, ec);
}

// ============================================================================
// 15. Wave 6 Track 8a: 110 MCP Tools — playtest_record_video, playtest_assert_semantic_iou, physics_create_vehicle_or_softbody
// ============================================================================
OOOVIO_TEST(Wave6_Track8_NewMcpTools110VideoIouAndPhysics) {
    fs::path tmp = fs::temp_directory_path() / ("ooovio_w6_mcp_" + Uuid7::New().ToString().substr(0, 8));
    fs::create_directories(tmp);

    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 480;
    cfg.height = 270;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    // Verify 120 MCP tools
    TSharedPtr<FJsonObject> tl;
    {
        std::string resp = srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":1,"method":"tools/list"})");
        auto r = TJsonReaderFactory<>::Create(FString(resp));
        CHECK(FJsonSerializer::Deserialize(r, tl) && tl.IsValid());
        const TSharedPtr<FJsonObject>* res = nullptr;
        const TArray<TSharedPtr<FJsonValue>>* tools = nullptr;
        CHECK(tl->TryGetObjectField(TEXT("result"), res) && (*res)->TryGetArrayField(TEXT("tools"), tools));
        CHECK_EQ(tools->Num(), 120);
    }

    // Spawn a prominent target actor in front of camera
    auto sp = CallMcpW6(srv, 2, "actor_spawn",
        R"({"kind":"static_mesh","shape":"box","size_cm":120,"location":[260,0,60],"color":[0.92,0.32,0.16,1.0]})");
    CHECK(sp.IsValid());
    FString actor_id;
    CHECK(sp->TryGetStringField(TEXT("actor_id"), actor_id) && !actor_id.IsEmpty());

    CallMcpW6(srv, 3, "camera_set_view",
        R"({"location":[-160,0,120],"look_at":[260,0,60],"fov":55})");

    // 1. world_export_usd with .usdc Binary Crate auto-dispatch
    const std::string usdc_out = (tmp / "mcp_scene.usdc").string();
    auto usd_r = CallMcpW6(srv, 4, "world_export_usd",
        std::string(R"({"output_path":")") + Telemetry::EscapeJson(usdc_out) + "\"}");
    CHECK(usd_r.IsValid());
    FString fmt_s;
    CHECK(usd_r->TryGetStringField(TEXT("format"), fmt_s) && fmt_s == TEXT("usdc"));
    CHECK(IsUsdCrateFile(usdc_out));

    // 2. physics_create_vehicle_or_softbody (all 3 kinds)
    auto v_r = CallMcpW6(srv, 5, "physics_create_vehicle_or_softbody",
        R"({"kind":"vehicle","origin":[0,0,75],"throttle":0.9,"steps":120})");
    CHECK(v_r.IsValid());
    double v_spd = 0.0;
    CHECK(v_r->TryGetNumberField(TEXT("forward_speed_kmh"), v_spd) && v_spd > 20.0);

    auto sb_r = CallMcpW6(srv, 6, "physics_create_vehicle_or_softbody",
        R"({"kind":"softbody","origin":[0,0,120],"nx":2,"ny":2,"nz":2,"steps":30})");
    CHECK(sb_r.IsValid());
    double sb_v = 0.0;
    CHECK(sb_r->TryGetNumberField(TEXT("current_volume"), sb_v) && sb_v > 10000.0);

    auto fs_r = CallMcpW6(srv, 7, "physics_create_vehicle_or_softbody",
        R"({"kind":"featherstone","origin":[0,0,300],"link_count":3,"steps":30})");
    CHECK(fs_r.IsValid());
    double drift = 1.0;
    CHECK(fs_r->TryGetNumberField(TEXT("joint_drift_cm"), drift) && drift < 1e-4);

    if (srv.GetRenderer() && srv.GetRenderer()->Device()) {
        // 3. playtest_assert_semantic_iou
        auto bboxes = CallMcpW6(srv, 8, "render_get_visible_actors_2d_bboxes", R"({"render_first":true})");
        CHECK(bboxes.IsValid());
        const TArray<TSharedPtr<FJsonValue>>* barr = nullptr;
        CHECK(bboxes->TryGetArrayField(TEXT("actors"), barr));
        double bx0 = 0, by0 = 0, bx1 = 0, by1 = 0;
        bool found_box = false;
        for (int32 i = 0; i < barr->Num(); ++i) {
            FString aid;
            if ((*barr)[i]->AsObject()->TryGetStringField(TEXT("actor_id"), aid) && aid == actor_id) {
                const TArray<TSharedPtr<FJsonValue>>* bb = nullptr;
                if ((*barr)[i]->AsObject()->TryGetArrayField(TEXT("bbox"), bb) && bb->Num() == 4) {
                    bx0 = (*bb)[0]->AsNumber(); by0 = (*bb)[1]->AsNumber();
                    bx1 = (*bb)[2]->AsNumber(); by1 = (*bb)[3]->AsNumber();
                    found_box = true;
                }
            }
        }
        CHECK(found_box);
        std::ostringstream iou_args;
        iou_args << "{\"actor_id\":\"" << actor_id.Std() << "\",\"expected_bbox\":["
                 << bx0 << "," << by0 << "," << bx1 << "," << by1 << "],\"min_iou\":0.85,\"render_first\":false}";
        auto iou_r = CallMcpW6(srv, 9, "playtest_assert_semantic_iou", iou_args.str());
        CHECK(iou_r.IsValid());
        bool passed = false;
        double iou = 0.0;
        CHECK(iou_r->TryGetBoolField(TEXT("passed"), passed) && passed);
        CHECK(iou_r->TryGetNumberField(TEXT("iou"), iou) && iou >= 0.95);

        // 4. playtest_record_video (hardware H.264 .mp4 encode + VideoToolbox decode verification!)
        const std::string mp4_out = (tmp / "playtest_w6.mp4").string();
        auto vid_r = CallMcpW6(srv, 10, "playtest_record_video",
            std::string(R"({"output_path":")") + Telemetry::EscapeJson(mp4_out) + R"(","steps":12,"fps":24})");
        CHECK(vid_r.IsValid());
        double vbytes = 0.0;
        CHECK(vid_r->TryGetNumberField(TEXT("bytes"), vbytes) && vbytes > 2000.0);
        CHECK(fs::exists(mp4_out));

        std::vector<FVioVideoFrame> decoded;
        float dec_fps = 0.f;
        CHECK(DecodeVideoFileHardware(mp4_out, decoded, dec_fps, 24));
        CHECK(decoded.size() >= 8u);
    } else if (ooovio_test::RequireLiveGpu()) {
        CHECK(false);
    }

    srv.Shutdown();
    std::error_code ec;
    fs::remove_all(tmp, ec);
}

// ============================================================================
// 16. Wave 6 Track 8b: Multi-Subsystem Stress & Video Showcase Visual Render
// ============================================================================
OOOVIO_TEST(Wave6_Track8_FourProjectStressAndVisualRender) {
    fs::path tmp = fs::temp_directory_path() / ("ooovio_w6_stress_" + Uuid7::New().ToString().substr(0, 8));
    fs::create_directories(tmp);

    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 960;
    cfg.height = 540;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    // Populate a rich 24-actor multi-material scene + UI overlay + live physics + H.264 video capture
    for (int i = 0; i < 16; ++i) {
        const double ang = static_cast<double>(i) * (6.2831853 / 16.0);
        const double rad = 220.0 + (i % 3) * 85.0;
        const double x = std::cos(ang) * rad;
        const double y = std::sin(ang) * rad;
        const double h = 45.0 + (i % 4) * 28.0;
        std::ostringstream sp;
        sp << "{\"kind\":\"static_mesh\",\"shape\":\"" << ((i % 2 == 0) ? "box" : "sphere")
           << "\",\"size_cm\":" << h
           << ",\"location\":[" << x << "," << y << "," << (h * 0.5) << "]"
           << ",\"color\":[" << (0.25 + 0.70 * ((i % 3) == 0))
           << "," << (0.25 + 0.70 * ((i % 3) == 1))
           << "," << (0.25 + 0.70 * ((i % 3) == 2)) << ",1.0]"
           << ",\"roughness\":" << (0.18 + 0.16 * (i % 4))
           << ",\"metallic\":" << ((i % 3 == 0) ? 0.80 : 0.10) << "}";
        CHECK(CallMcpW6(srv, 10 + i, "actor_spawn", sp.str()).IsValid());
    }
    CallMcpW6(srv, 40, "ui_create_widget",
        R"({"title":"OOOVIO ENGINE — WAVE 6 4-PROJECT PARITY & VIDEO","rich_text":"Metal 3 + Vulkan 1.3 TAAU | ARM64 JIT | OpenUSD Crate | Pacejka + FEM + ABA","slider_value":0.88,"checked":true})");
    CallMcpW6(srv, 41, "camera_set_view",
        R"({"location":[-560,-420,275],"look_at":[0,0,55],"fov":52})");
    CallMcpW6(srv, 42, "physics_create_vehicle_or_softbody",
        R"({"kind":"vehicle","origin":[0,0,75],"throttle":0.85,"steps":60})");
    CallMcpW6(srv, 43, "world_tick", R"({"steps":20,"dt":0.0166667})");

    if (ooovio_test::HasLivePlatformGpu()) {
        const std::string png_out = std::string(kWave6ArtifactDir2) + "/wave6_track8_4project_stress_and_video.png";
        auto cap = CallMcpW6(srv, 44, "render_frame_and_capture",
            std::string(R"({"output_path":")") + Telemetry::EscapeJson(png_out) + "\"}");
        CHECK(cap.IsValid());
        CHECK(fs::exists(png_out) && fs::file_size(png_out) > 20000u);

        const std::string mp4_out = (tmp / "stress_w6.mp4").string();
        auto vid = CallMcpW6(srv, 45, "playtest_record_video",
            std::string(R"({"output_path":")") + Telemetry::EscapeJson(mp4_out) + R"(","steps":10,"fps":30})");
        CHECK(vid.IsValid());
        CHECK(fs::exists(mp4_out) && fs::file_size(mp4_out) > 4000u);
    } else if (ooovio_test::RequireLiveGpu()) {
        CHECK(false);
    }

    srv.Shutdown();
    std::error_code ec;
    fs::remove_all(tmp, ec);
}
