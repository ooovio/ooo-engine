#include "test_framework.h"
#include "test_platform_helpers.h"

#include "ooovio/mcp_server.h"
#include "ooovio/renderer.h"
#include "ooovio/rhi.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/vio_anim_ext.h"
#include "ooovio/vio_control_rig.h"
#include "ooovio/vio_net_advanced.h"
#include "ooovio/vio_script_arm64_jit.h"
#include "ooovio/vio_script_x64_jit.h"
#include "ooovio/vio_script_jit.h"

#include "ue/Dom/JsonObject.h"
#include "ue/Engine/SkeletalMesh.h"
#include "ue/Engine/World.h"
#include "ue/Serialization/JsonSerializer.h"

#include <cstring>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace ooovio;

static const std::string kWave7ArtifactDirB = ooovio_test::ArtifactDir();

GpuMat4 MulMat4W7B(const GpuMat4& a, const GpuMat4& b) {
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

GpuMat4 MakeLookAtW7B(const FVector& eye, const FVector& target) {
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

GpuMat4 MakePerspW7B(float fov_deg, float aspect, float zn, float zf) {
    const float f = 1.0f / std::tan(fov_deg * 0.5f * 3.14159265f / 180.0f);
    GpuMat4 P{};
    P.m[0] = f / aspect; P.m[5] = f; P.m[10] = zf / (zf - zn); P.m[11] = 1.0f; P.m[14] = -(zn * zf) / (zf - zn);
    return P;
}

GpuMat4 MakeOrthoLightW7B(const FVector& sun_dir, const FVector& center, float he, float zn, float zf) {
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
    return MulMat4W7B(P, V);
}

GpuFrameConstants MakeStudioFrameW7B(const FVector& eye, const FVector& target, float aspect) {
    GpuFrameConstants f{};
    GpuMat4 V = MakeLookAtW7B(eye, target);
    GpuMat4 P = MakePerspW7B(48.0f, aspect, 5.0f, 15000.0f);
    f.view_proj = MulMat4W7B(P, V);
    f.inv_view_proj = InvertMat4(f.view_proj);
    f.prev_view_proj = f.view_proj;
    FVector sun_dir = FVector(-0.55, -0.42, 0.72).GetSafeNormal();
    f.cascade_view_proj[0] = MakeOrthoLightW7B(sun_dir, target, 450.f, 10.f, 3500.f);
    f.cascade_view_proj[1] = MakeOrthoLightW7B(sun_dir, target, 1200.f, 10.f, 5000.f);
    f.cascade_view_proj[2] = MakeOrthoLightW7B(sun_dir, target, 3200.f, 10.f, 8000.f);
    f.cascade_splits[0] = 500.f; f.cascade_splits[1] = 1500.f; f.cascade_splits[2] = 4000.f;
    f.camera_pos[0] = static_cast<float>(eye.X); f.camera_pos[1] = static_cast<float>(eye.Y);
    f.camera_pos[2] = static_cast<float>(eye.Z); f.camera_pos[3] = 1.0f;
    f.sun_dir[0] = static_cast<float>(sun_dir.X); f.sun_dir[1] = static_cast<float>(sun_dir.Y);
    f.sun_dir[2] = static_cast<float>(sun_dir.Z); f.sun_dir[3] = 3.2f;
    f.sun_color[0] = 1.0f; f.sun_color[1] = 0.94f; f.sun_color[2] = 0.84f; f.sun_color[3] = 1.05f;
    f.sky_color[0] = 0.42f; f.sky_color[1] = 0.64f; f.sky_color[2] = 0.92f; f.sky_color[3] = 0.12f;
    f.scene_tint[0] = 1.0f; f.scene_tint[1] = 1.0f; f.scene_tint[2] = 1.0f; f.scene_tint[3] = 1.0f;
    f.post_params[0] = 0.10f; f.post_params[1] = 0.18f; f.post_params[2] = 5.0f; f.post_params[3] = 0.0f;
    f.shadow_params[0] = 1.0f; f.shadow_params[1] = 0.0018f; f.shadow_params[2] = 1.0f / 2048.0f; f.shadow_params[3] = 1800.0f;
    f.jitter_params[3] = static_cast<float>(1u | 2u | 4u);
    return f;
}

void BuildBoxW7B(float hx, float hy, float hz, uint8_t r, uint8_t g, uint8_t b,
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

void BuildSphereW7B(float radius, int rings, int segs, uint8_t r, uint8_t g, uint8_t b,
                    std::vector<GpuVertex>& out_v, std::vector<uint32_t>& out_i) {
    out_v.clear(); out_i.clear();
    for (int ri = 0; ri <= rings; ++ri) {
        const float phi = static_cast<float>(ri) / static_cast<float>(rings) * 3.14159265f;
        const float sp = std::sin(phi), cp = std::cos(phi);
        for (int s = 0; s <= segs; ++s) {
            const float th = static_cast<float>(s) / static_cast<float>(segs) * 6.2831853f;
            const float nx = sp * std::cos(th), ny = sp * std::sin(th), nz = cp;
            GpuVertex gv{};
            gv.pos[0] = nx * radius; gv.pos[1] = ny * radius; gv.pos[2] = nz * radius;
            gv.u = static_cast<float>(s) / static_cast<float>(segs);
            gv.v = static_cast<float>(ri) / static_cast<float>(rings);
            gv.normal[0] = PackSNorm16(nx); gv.normal[1] = PackSNorm16(ny); gv.normal[2] = PackSNorm16(nz);
            gv.color[0] = r; gv.color[1] = g; gv.color[2] = b; gv.color[3] = 255u;
            out_v.push_back(gv);
        }
    }
    for (int ri = 0; ri < rings; ++ri) {
        for (int s = 0; s < segs; ++s) {
            uint32_t a = static_cast<uint32_t>(ri * (segs + 1) + s);
            uint32_t b0 = a + 1u;
            uint32_t c = static_cast<uint32_t>((ri + 1) * (segs + 1) + s);
            uint32_t d = c + 1u;
            out_i.push_back(a); out_i.push_back(c); out_i.push_back(b0);
            out_i.push_back(b0); out_i.push_back(c); out_i.push_back(d);
        }
    }
}

void AppendBonePrismW7B(const FVector& a, const FVector& b, float radius,
                        uint8_t cr, uint8_t cg, uint8_t cb,
                        std::vector<GpuVertex>& verts, std::vector<uint32_t>& idxs) {
    FVector d = b - a;
    double len = d.Size();
    if (len < 1e-3) return;
    FVector axis = d / len;
    FVector ref = (std::fabs(axis.Z) < 0.9) ? FVector(0, 0, 1) : FVector(1, 0, 0);
    FVector u = FVector::CrossProduct(axis, ref).GetSafeNormal() * radius;
    FVector v = FVector::CrossProduct(axis, u).GetSafeNormal() * radius;
    const FVector ring[4] = {u, v, -u, -v};
    for (int s = 0; s < 4; ++s) {
        int s1 = (s + 1) & 3;
        FVector p0 = a + ring[s], p1 = a + ring[s1], p2 = b + ring[s1], p3 = b + ring[s];
        FVector fn = FVector::CrossProduct(p1 - p0, p3 - p0).GetSafeNormal();
        uint32_t base = static_cast<uint32_t>(verts.size());
        const FVector pts[4] = {p0, p1, p2, p3};
        for (int k = 0; k < 4; ++k) {
            GpuVertex gv{};
            gv.pos[0] = static_cast<float>(pts[k].X);
            gv.pos[1] = static_cast<float>(pts[k].Y);
            gv.pos[2] = static_cast<float>(pts[k].Z);
            gv.normal[0] = PackSNorm16(static_cast<float>(fn.X));
            gv.normal[1] = PackSNorm16(static_cast<float>(fn.Y));
            gv.normal[2] = PackSNorm16(static_cast<float>(fn.Z));
            gv.color[0] = cr; gv.color[1] = cg; gv.color[2] = cb; gv.color[3] = 255u;
            verts.push_back(gv);
        }
        idxs.push_back(base + 0); idxs.push_back(base + 1); idxs.push_back(base + 2);
        idxs.push_back(base + 0); idxs.push_back(base + 2); idxs.push_back(base + 3);
    }
}

FReferenceSkeleton BuildHumanoidSkelW7B(int32& pelvis, int32& spine01, int32& spine02, int32& chest,
                                        int32& l_thigh, int32& l_calf, int32& l_foot,
                                        int32& r_thigh, int32& r_calf, int32& r_foot,
                                        int32& l_upper_arm, int32& l_forearm, int32& l_hand,
                                        int32& r_upper_arm, int32& r_forearm, int32& r_hand) {
    FReferenceSkeleton skel;
    auto addB = [&](const char* nm, int32 p, const FVector& pos) -> int32 {
        int32 idx = skel.RefBoneInfo.Num();
        skel.RefBoneInfo.Add(FMeshBoneInfo(FName(nm), p));
        skel.RefBonePose.Add(FTransform(FQuat::Identity, pos, FVector::OneVector));
        return idx;
    };
    pelvis      = addB("pelvis",      -1,          FVector(0, 0, 95));
    spine01     = addB("spine_01",    pelvis,      FVector(0, 0, 18));
    spine02     = addB("spine_02",    spine01,     FVector(0, 0, 20));
    chest       = addB("chest",       spine02,     FVector(0, 0, 20));
    l_thigh     = addB("l_thigh",     pelvis,      FVector(0, -12, -5));
    l_calf      = addB("l_calf",      l_thigh,     FVector(4, 0, -45));
    l_foot      = addB("l_foot",      l_calf,      FVector(22, 0, -45));
    r_thigh     = addB("r_thigh",     pelvis,      FVector(0, 12, -5));
    r_calf      = addB("r_calf",      r_thigh,     FVector(-4, 0, -45));
    r_foot      = addB("r_foot",      r_calf,      FVector(-22, 0, -45));
    l_upper_arm = addB("l_upper_arm", chest,       FVector(0, -22, 0));
    l_forearm   = addB("l_forearm",   l_upper_arm, FVector(12, -16, -18));
    l_hand      = addB("l_hand",      l_forearm,   FVector(22, -8, -14));
    r_upper_arm = addB("r_upper_arm", chest,       FVector(0, 22, 0));
    r_forearm   = addB("r_forearm",   r_upper_arm, FVector(12, 16, -18));
    r_hand      = addB("r_hand",      r_forearm,   FVector(22, 8, -14));
    return skel;
}

TSharedPtr<FJsonObject> CallMcpW7(McpServer& srv, int id, const std::string& name, const std::string& args_json) {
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

} // namespace

// ============================================================================
// 9. Wave 7 Track 5: GPU Compute XPBD Cloth & Groom Hair Solver + 1280x720 Render
// ============================================================================
OOOVIO_TEST(Wave7_Track5_GpuXpbdClothAndGroomHair) {
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave7_Track5_GpuXpbdClothAndGroomHair");
    auto dev = ooovio_test::CreatePlatformTestRHIDevice();
    CHECK(dev != nullptr);
    CHECK(dev->Initialize(1280, 720, true, nullptr));

    // 1. 20x20 XPBD Cloth Banner + Metallic Sphere Collider on GPU
    const int nx = 20, ny = 20;
    const float spacing = 8.0f;
    const float cloth_x0 = -170.0f;
    std::vector<GpuClothParticle> cloth_pts(static_cast<size_t>(nx * ny));
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            auto& p = cloth_pts[static_cast<size_t>(y * nx + x)];
            const float px = cloth_x0 + (static_cast<float>(x) - (nx - 1) * 0.5f) * spacing;
            const float py = 0.0f;
            const float pz = 215.0f - static_cast<float>(y) * spacing;
            p.pos_invmass[0] = px; p.pos_invmass[1] = py; p.pos_invmass[2] = pz;
            p.pos_invmass[3] = (y == 0) ? 0.0f : 1.0f; // Pin top row
            p.prev_pos_pad[0] = px; p.prev_pos_pad[1] = py; p.prev_pos_pad[2] = pz;
            p.prev_pos_pad[3] = 0.012f;
        }
    }
    std::vector<GpuClothConstraint> cloth_cs;
    auto addC = [&](int i0, int i1, float rest, float comp) {
        cloth_cs.push_back({static_cast<uint32_t>(i0), static_cast<uint32_t>(i1), rest, comp});
    };
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            int i = y * nx + x;
            if (x + 1 < nx) addC(i, i + 1, spacing, 1e-5f);
            if (y + 1 < ny) addC(i, i + nx, spacing, 1e-5f);
            if (x + 1 < nx && y + 1 < ny) {
                addC(i, i + nx + 1, spacing * 1.4142135f, 5e-5f);
                addC(i + 1, i + nx, spacing * 1.4142135f, 5e-5f);
            }
            if (x + 2 < nx) addC(i, i + 2, spacing * 2.0f, 3e-4f);
            if (y + 2 < ny) addC(i, i + nx * 2, spacing * 2.0f, 3e-4f);
        }
    }

    const FVector sphere_c(cloth_x0, 26.0, 118.0);
    const float sphere_r = 40.0f;
    GpuClothStepParams cp{};
    cp.gravity_dt[0] = 0.f; cp.gravity_dt[1] = 0.f; cp.gravity_dt[2] = -980.f; cp.gravity_dt[3] = 1.0f / 60.0f;
    cp.wind_turb[0] = 85.f; cp.wind_turb[1] = 420.f; cp.wind_turb[2] = 20.f;
    cp.sphere_col[0] = static_cast<float>(sphere_c.X);
    cp.sphere_col[1] = static_cast<float>(sphere_c.Y);
    cp.sphere_col[2] = static_cast<float>(sphere_c.Z);
    cp.sphere_col[3] = sphere_r;
    cp.counts[0] = static_cast<uint32_t>(cloth_pts.size());
    cp.counts[1] = static_cast<uint32_t>(cloth_cs.size());
    cp.counts[2] = 6u;
    cp.counts[3] = 1u;

    for (int step = 0; step < 60; ++step) {
        cp.wind_turb[3] = step * (1.0f / 60.0f);
        CHECK(dev->StepClothXpbdGpu(cp, cloth_cs, cloth_pts));
    }

    // Verify top row pinned, cloth deflected by wind, zero sphere penetration
    for (int x = 0; x < nx; ++x) {
        const float exp_x = cloth_x0 + (static_cast<float>(x) - (nx - 1) * 0.5f) * spacing;
        CHECK(std::fabs(cloth_pts[static_cast<size_t>(x)].pos_invmass[0] - exp_x) < 1e-3f);
        CHECK(std::fabs(cloth_pts[static_cast<size_t>(x)].pos_invmass[2] - 215.0f) < 1e-3f);
    }
    float max_y_deflect = 0.0f;
    float min_sphere_clear = 1e9f;
    for (const auto& p : cloth_pts) {
        max_y_deflect = std::max(max_y_deflect, std::fabs(p.pos_invmass[1]));
        const float dx = p.pos_invmass[0] - static_cast<float>(sphere_c.X);
        const float dy = p.pos_invmass[1] - static_cast<float>(sphere_c.Y);
        const float dz = p.pos_invmass[2] - static_cast<float>(sphere_c.Z);
        min_sphere_clear = std::min(min_sphere_clear, std::sqrt(dx * dx + dy * dy + dz * dz) - sphere_r);
    }
    CHECK(max_y_deflect > 25.0f);
    CHECK(min_sphere_clear >= -0.5f);

    // 2. 128-Strand Groom Hair Simulation on GPU around Head Sphere
    const uint32_t num_strands = 128u;
    const uint32_t pps = 12u;
    const FVector head_c(115.0, 0.0, 145.0);
    const float head_r = 34.0f;
    const float seg_len = 9.5f;
    std::vector<GpuHairPoint> rest_hair(num_strands * pps);
    for (uint32_t s = 0; s < num_strands; ++s) {
        // Fibonacci hemisphere scalp distribution
        const float frac = (static_cast<float>(s) + 0.5f) / static_cast<float>(num_strands);
        const float phi = std::acos(std::clamp(1.0f - frac * 0.88f, -1.0f, 1.0f));
        const float theta = 2.39996323f * static_cast<float>(s);
        const float nx_s = std::sin(phi) * std::cos(theta);
        const float ny_s = std::sin(phi) * std::sin(theta);
        const float nz_s = std::cos(phi);
        const FVector root(head_c.X + nx_s * (head_r + 0.6f),
                           head_c.Y + ny_s * (head_r + 0.6f),
                           head_c.Z + nz_s * (head_r + 0.6f));
        const FVector out_dir(nx_s * 0.45, ny_s * 0.45, -0.85);
        const FVector dir = out_dir.GetSafeNormal();
        for (uint32_t j = 0; j < pps; ++j) {
            auto& hp = rest_hair[s * pps + j];
            const FVector p = root + dir * (seg_len * static_cast<float>(j));
            hp.pos_invmass[0] = static_cast<float>(p.X);
            hp.pos_invmass[1] = static_cast<float>(p.Y);
            hp.pos_invmass[2] = static_cast<float>(p.Z);
            hp.pos_invmass[3] = (j == 0u) ? 0.0f : 1.0f;
            hp.prev_pos_restlen[0] = static_cast<float>(p.X);
            hp.prev_pos_restlen[1] = static_cast<float>(p.Y);
            hp.prev_pos_restlen[2] = static_cast<float>(p.Z);
            hp.prev_pos_restlen[3] = seg_len;
        }
    }
    std::vector<GpuHairPoint> sim_hair = rest_hair;
    GpuHairStepParams hsp{};
    hsp.gravity_dt[0] = 0.f; hsp.gravity_dt[1] = 0.f; hsp.gravity_dt[2] = -980.f; hsp.gravity_dt[3] = 1.0f / 60.0f;
    hsp.wind_stiff[0] = 360.f; hsp.wind_stiff[1] = 280.f; hsp.wind_stiff[2] = 60.f; hsp.wind_stiff[3] = 0.14f;
    hsp.sphere_col[0] = static_cast<float>(head_c.X);
    hsp.sphere_col[1] = static_cast<float>(head_c.Y);
    hsp.sphere_col[2] = static_cast<float>(head_c.Z);
    hsp.sphere_col[3] = head_r;
    hsp.counts[0] = num_strands; hsp.counts[1] = pps; hsp.counts[2] = 6u;

    for (int step = 0; step < 60; ++step) {
        hsp.counts[3] = static_cast<uint32_t>(step * 16);
        CHECK(dev->StepGroomHairGpu(hsp, rest_hair, sim_hair));
    }
    float max_tip_move = 0.0f;
    for (uint32_t s = 0; s < num_strands; ++s) {
        const auto& r0 = rest_hair[s * pps];
        const auto& s0 = sim_hair[s * pps];
        CHECK(std::fabs(r0.pos_invmass[0] - s0.pos_invmass[0]) < 1e-3f);
        const auto& rt = rest_hair[s * pps + (pps - 1u)];
        const auto& st = sim_hair[s * pps + (pps - 1u)];
        const float dx = st.pos_invmass[0] - rt.pos_invmass[0];
        const float dy = st.pos_invmass[1] - rt.pos_invmass[1];
        const float dz = st.pos_invmass[2] - rt.pos_invmass[2];
        max_tip_move = std::max(max_tip_move, std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    CHECK(max_tip_move > 5.0f);

    // 3. Build 3D geometry & render 1280x720 showcase frame
    std::vector<GpuVertex> floor_v, sphere_v, head_v, cloth_v, hair_v;
    std::vector<uint32_t> floor_i, sphere_i, head_i, cloth_i, hair_i;
    BuildBoxW7B(650.f, 650.f, 8.f, 92, 98, 108, floor_v, floor_i);
    BuildSphereW7B(sphere_r - 2.2f, 24, 36, 232, 186, 84, sphere_v, sphere_i);
    BuildSphereW7B(head_r - 1.2f, 24, 36, 212, 174, 148, head_v, head_i);

    // Cloth mesh with smooth vertex normals
    cloth_v.resize(cloth_pts.size());
    std::vector<FVector> cnorms(cloth_pts.size(), FVector::ZeroVector);
    for (int y = 0; y < ny - 1; ++y) {
        for (int x = 0; x < nx - 1; ++x) {
            uint32_t i00 = static_cast<uint32_t>(y * nx + x);
            uint32_t i10 = i00 + 1u, i01 = i00 + static_cast<uint32_t>(nx), i11 = i01 + 1u;
            auto posOf = [&](uint32_t idx) {
                const auto& p = cloth_pts[idx].pos_invmass;
                return FVector(p[0], p[1], p[2]);
            };
            FVector n0 = FVector::CrossProduct(posOf(i10) - posOf(i00), posOf(i11) - posOf(i00));
            FVector n1 = FVector::CrossProduct(posOf(i11) - posOf(i00), posOf(i01) - posOf(i00));
            cnorms[i00] = cnorms[i00] + n0 + n1;
            cnorms[i10] = cnorms[i10] + n0;
            cnorms[i11] = cnorms[i11] + n0 + n1;
            cnorms[i01] = cnorms[i01] + n1;
            cloth_i.push_back(i00); cloth_i.push_back(i10); cloth_i.push_back(i11);
            cloth_i.push_back(i00); cloth_i.push_back(i11); cloth_i.push_back(i01);
            // Backface so both sides of draped silk render cleanly
            cloth_i.push_back(i00); cloth_i.push_back(i11); cloth_i.push_back(i10);
            cloth_i.push_back(i00); cloth_i.push_back(i01); cloth_i.push_back(i11);
        }
    }
    for (size_t i = 0; i < cloth_pts.size(); ++i) {
        auto& gv = cloth_v[i];
        gv.pos[0] = cloth_pts[i].pos_invmass[0];
        gv.pos[1] = cloth_pts[i].pos_invmass[1];
        gv.pos[2] = cloth_pts[i].pos_invmass[2];
        FVector n = cnorms[i].GetSafeNormal(SMALL_NUMBER, FVector(0, -1, 0));
        gv.normal[0] = PackSNorm16(static_cast<float>(n.X));
        gv.normal[1] = PackSNorm16(static_cast<float>(n.Y));
        gv.normal[2] = PackSNorm16(static_cast<float>(n.Z));
        const float vgrad = static_cast<float>(i / nx) / static_cast<float>(ny - 1);
        gv.color[0] = static_cast<uint8_t>(220 - vgrad * 45);
        gv.color[1] = static_cast<uint8_t>(42 + vgrad * 35);
        gv.color[2] = static_cast<uint8_t>(55 + vgrad * 30);
        gv.color[3] = 255u;
    }

    // Hair ribbons for all 128 GPU-simulated strands
    for (uint32_t s = 0; s < num_strands; ++s) {
        for (uint32_t j = 0; j + 1u < pps; ++j) {
            const auto& p0 = sim_hair[s * pps + j].pos_invmass;
            const auto& p1 = sim_hair[s * pps + j + 1u].pos_invmass;
            const float t = static_cast<float>(j) / static_cast<float>(pps - 1u);
            const uint8_t cr = static_cast<uint8_t>(75 + t * 110);
            const uint8_t cg = static_cast<uint8_t>(42 + t * 65);
            const uint8_t cb = static_cast<uint8_t>(22 + t * 28);
            AppendBonePrismW7B(FVector(p0[0], p0[1], p0[2]), FVector(p1[0], p1[1], p1[2]),
                               1.6f * (1.0f - 0.5f * t), cr, cg, cb, hair_v, hair_i);
        }
    }

    const Uuid7 m_floor = Uuid7::New(), m_sph = Uuid7::New(), m_head = Uuid7::New(), m_cloth = Uuid7::New(), m_hair = Uuid7::New();
    CHECK(dev->UploadStaticMesh(m_floor, floor_v.data(), static_cast<uint32_t>(floor_v.size()), floor_i.data(), static_cast<uint32_t>(floor_i.size()), 1));
    CHECK(dev->UploadStaticMesh(m_sph, sphere_v.data(), static_cast<uint32_t>(sphere_v.size()), sphere_i.data(), static_cast<uint32_t>(sphere_i.size()), 1));
    CHECK(dev->UploadStaticMesh(m_head, head_v.data(), static_cast<uint32_t>(head_v.size()), head_i.data(), static_cast<uint32_t>(head_i.size()), 1));
    CHECK(dev->UploadStaticMesh(m_cloth, cloth_v.data(), static_cast<uint32_t>(cloth_v.size()), cloth_i.data(), static_cast<uint32_t>(cloth_i.size()), 1));
    CHECK(dev->UploadStaticMesh(m_hair, hair_v.data(), static_cast<uint32_t>(hair_v.size()), hair_i.data(), static_cast<uint32_t>(hair_i.size()), 1));

    GpuFrameConstants frame = MakeStudioFrameW7B(FVector(-30.0, -440.0, 210.0), FVector(-25.0, 10.0, 130.0), 1280.0f / 720.0f);
    std::vector<RenderDrawItem> draws;
    auto pushDraw = [&](Uuid7 mid, const FVector& pos, float rough, float metal, float mat_type = 0.0f) {
        RenderDrawItem d{};
        d.mesh_id = mid;
        d.uniforms.model = MakeModelMatrix(FTransform(FQuat::Identity, pos, FVector::OneVector));
        d.uniforms.base_color[0] = 1.f; d.uniforms.base_color[1] = 1.f; d.uniforms.base_color[2] = 1.f; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = rough; d.uniforms.material_params[1] = metal;
        d.uniforms.material_flags[2] = mat_type;
        d.uniforms.material_flags[3] = 1.0f;
        d.bound_origin[0] = static_cast<float>(pos.X); d.bound_origin[1] = static_cast<float>(pos.Y); d.bound_origin[2] = static_cast<float>(pos.Z);
        d.bound_radius = 450.f;
        draws.push_back(d);
    };
    pushDraw(m_floor, FVector(0.0, 0.0, -8.0), 0.72f, 0.05f);
    pushDraw(m_sph,   sphere_c,                0.22f, 0.85f);
    pushDraw(m_head,  head_c,                  0.45f, 0.04f);
    pushDraw(m_cloth, FVector::ZeroVector,     0.55f, 0.05f);
    pushDraw(m_hair,  FVector::ZeroVector,     0.38f, 0.08f, 2.0f);

    CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
    const std::string png_out = std::string(kWave7ArtifactDirB) + "/wave7_track5_gpu_cloth_and_groom_hair.png";
    CHECK(dev->SaveLastFramePNG(png_out));
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 12000u);
    dev->Shutdown();
}

// ============================================================================
// 10. Wave 7 Track 6: ARM64 NEON 128-bit SIMD Batch Kernels + Math Intrinsics
// ============================================================================
OOOVIO_TEST(Wave7_Track6_Arm64NeonSimdBatchAndMathIntrinsics) {
    constexpr size_t kN = 4096u;
    std::vector<FVioSimdVec4> a(kN), b(kN), out_v(kN);
    std::vector<float> out_s(kN, 0.0f);
    for (size_t i = 0; i < kN; ++i) {
        const float fi = static_cast<float>(i);
        a[i] = {std::sin(fi * 0.017f) * 5.0f + 1.0f, std::cos(fi * 0.023f) * 4.0f - 0.5f, (fi - 2048.0f) * 0.003f, 1.0f};
        b[i] = {std::cos(fi * 0.019f) * 3.0f - 0.7f, std::sin(fi * 0.029f) * 2.5f + 0.8f, std::sin(fi * 0.011f) * 2.0f, 0.5f};
    }
    a[0] = {0.0f, 0.0f, 0.0f, 0.0f}; // zero-vector Normalize safety check

    const float param = 0.37f;
    const EVioNeonVecOp all_ops[9] = {
        EVioNeonVecOp::Add, EVioNeonVecOp::Sub, EVioNeonVecOp::Scale, EVioNeonVecOp::Mad,
        EVioNeonVecOp::Dot, EVioNeonVecOp::Cross, EVioNeonVecOp::Length, EVioNeonVecOp::Normalize, EVioNeonVecOp::Lerp
    };

    for (EVioNeonVecOp op : all_ops) {
        std::string err;
#if defined(__x86_64__) || defined(_M_X64)
        auto kernel = FVioX64JitCompiler::CompileVectorBatchOp(op, &err);
        CHECK(kernel != nullptr && kernel->code_ptr != nullptr && kernel->is_simd_batch);
        CHECK(FVioX64JitCompiler::ExecuteVectorBatch(*kernel, op, a.data(), b.data(), out_v.data(), out_s.data(), kN, param));
#else
        FVioArm64NeonBatchKernel kernel = FVioArm64NeonBatchKernel::Compile(op, &err);
        CHECK(kernel.IsValid());
        CHECK(kernel.Execute(a.data(), b.data(), out_v.data(), out_s.data(), kN, param));
#endif

        float max_err = 0.0f;
        for (size_t i = 0; i < kN; ++i) {
            const auto& u = a[i];
            const auto& v = b[i];
            if (op == EVioNeonVecOp::Dot) {
                float ref = u.x * v.x + u.y * v.y + u.z * v.z;
                max_err = std::max(max_err, std::fabs(out_s[i] - ref));
            } else if (op == EVioNeonVecOp::Length) {
                float ref = std::sqrt(u.x * u.x + u.y * u.y + u.z * u.z);
                max_err = std::max(max_err, std::fabs(out_s[i] - ref));
            } else if (op == EVioNeonVecOp::Cross) {
                float rx = u.y * v.z - u.z * v.y;
                float ry = u.z * v.x - u.x * v.z;
                float rz = u.x * v.y - u.y * v.x;
                max_err = std::max({max_err, std::fabs(out_v[i].x - rx), std::fabs(out_v[i].y - ry), std::fabs(out_v[i].z - rz)});
            } else if (op == EVioNeonVecOp::Normalize) {
                float l = std::sqrt(u.x * u.x + u.y * u.y + u.z * u.z);
                float rx = (l > 1e-12f) ? (u.x / l) : 0.0f;
                float ry = (l > 1e-12f) ? (u.y / l) : 0.0f;
                float rz = (l > 1e-12f) ? (u.z / l) : 0.0f;
                max_err = std::max({max_err, std::fabs(out_v[i].x - rx), std::fabs(out_v[i].y - ry), std::fabs(out_v[i].z - rz)});
            } else {
                float rx = 0, ry = 0, rz = 0, rw = 0;
                if (op == EVioNeonVecOp::Add)        { rx = u.x + v.x; ry = u.y + v.y; rz = u.z + v.z; rw = u.w + v.w; }
                else if (op == EVioNeonVecOp::Sub)   { rx = u.x - v.x; ry = u.y - v.y; rz = u.z - v.z; rw = u.w - v.w; }
                else if (op == EVioNeonVecOp::Scale) { rx = u.x * param; ry = u.y * param; rz = u.z * param; rw = u.w * param; }
                else if (op == EVioNeonVecOp::Mad)   { rx = u.x * param + v.x; ry = u.y * param + v.y; rz = u.z * param + v.z; rw = u.w * param + v.w; }
                else if (op == EVioNeonVecOp::Lerp)  { rx = u.x + (v.x - u.x) * param; ry = u.y + (v.y - u.y) * param; rz = u.z + (v.z - u.z) * param; rw = u.w + (v.w - u.w) * param; }
                max_err = std::max({max_err, std::fabs(out_v[i].x - rx), std::fabs(out_v[i].y - ry),
                                    std::fabs(out_v[i].z - rz), std::fabs(out_v[i].w - rw)});
            }
        }
        CHECK(max_err < 1e-4f);
    }

    // 2. Hardware FP + Trampoline Math Intrinsics (Sqrt, Sin, Cos, Abs, Min, Max)
    FVioRegProgram prog;
    prog.num_regs = 10;
    auto pushI = [&](EVioRegOp op, uint16_t dst, uint16_t a, uint16_t b, double f64 = 0.0) {
        FVioRegInstr ins{};
        ins.op = op; ins.dst = dst; ins.src_a = a; ins.src_b = b; ins.imm_f64 = f64;
        prog.instrs.push_back(ins);
    };
    pushI(EVioRegOp::LoadDouble, 0, 0, 0, -9.0);
    pushI(EVioRegOp::Abs,        1, 0, 0);
    pushI(EVioRegOp::Sqrt,       2, 1, 0);
    pushI(EVioRegOp::LoadDouble, 3, 0, 0, 0.7);
    pushI(EVioRegOp::Sin,        4, 3, 0);
    pushI(EVioRegOp::Cos,        5, 3, 0);
    pushI(EVioRegOp::Mul,        4, 4, 4);
    pushI(EVioRegOp::Mul,        5, 5, 5);
    pushI(EVioRegOp::Add,        6, 4, 5);
    pushI(EVioRegOp::Min,        7, 2, 6);
    pushI(EVioRegOp::Max,        8, 2, 6);
    pushI(EVioRegOp::Add,        9, 7, 8);
    pushI(EVioRegOp::Return,     0, 9, 0);

    FVioScriptValue interp_res;
    CHECK(FVioScriptOptimizer::Execute(prog, {}, &interp_res));
    CHECK(std::fabs(interp_res.AsDouble() - 4.0) < 1e-9);

#if defined(__x86_64__) || defined(_M_X64)
    using HostJit7 = FVioX64JitCompiler;
#else
    using HostJit7 = FVioArm64JitCompiler;
#endif
    std::string jit_err;
    auto blk = HostJit7::Compile(prog, &jit_err);
    CHECK(blk != nullptr && blk->code_ptr != nullptr);
    CHECK(blk->is_double_mode);
    std::vector<double> regs(std::max<size_t>(16u, prog.num_regs), 0.0);
    double jit_val = 0.0;
    int64_t jit_status = -1;
    CHECK(HostJit7::ExecuteDouble(*blk, regs.data(), regs.size(), 100000, jit_val, jit_status));
    CHECK_EQ(jit_status, HostJit7::kStatusOk);
    CHECK(std::fabs(jit_val - interp_res.AsDouble()) < 1e-9);
}

// ============================================================================
// 11. Wave 7 Track 7a: Orientation Warping & Stride Warping
// ============================================================================
OOOVIO_TEST(Wave7_Track7_OrientationAndStrideWarping) {
    int32 pelvis, s1, s2, chest, lt, lc, lf, rt, rc, rf, lua, lfa, lh, rua, rfa, rh;
    FReferenceSkeleton skel = BuildHumanoidSkelW7B(pelvis, s1, s2, chest, lt, lc, lf, rt, rc, rf, lua, lfa, lh, rua, rfa, rh);

    TArray<FTransform> local_pose = skel.RefBonePose;
    FVioOrientationWarpingNode ow;
    ow.pelvis_bone = pelvis;
    ow.spine_bones = {s1, s2, chest};
    ow.locomotion_angle_deg = 45.0f;
    ow.Evaluate(skel, local_pose);
    CHECK(std::fabs(ow.last_applied_warp_deg - 45.0f) < 0.05f);

    TArray<FTransform> cs_pose;
    cs_pose.SetNum(local_pose.Num());
    for (int32 i = 0; i < local_pose.Num(); ++i) {
        int32 p = skel.GetParentIndex(i);
        cs_pose[i] = (p >= 0) ? (local_pose[i] * cs_pose[p]) : local_pose[i];
    }
    const double pelvis_yaw = cs_pose[pelvis].GetRotation().Rotator().Yaw;
    const double chest_yaw  = cs_pose[chest].GetRotation().Rotator().Yaw;
    CHECK(std::fabs(pelvis_yaw - 45.0) < 0.2);
    CHECK(std::fabs(chest_yaw) < 0.2);

    // Stride Warping at 1.5x speed
    TArray<FTransform> cs_stride;
    cs_stride.SetNum(skel.RefBonePose.Num());
    for (int32 i = 0; i < skel.RefBonePose.Num(); ++i) {
        int32 p = skel.GetParentIndex(i);
        cs_stride[i] = (p >= 0) ? (skel.RefBonePose[i] * cs_stride[p]) : skel.RefBonePose[i];
    }
    const double orig_stride = std::fabs(cs_stride[lf].GetTranslation().X - cs_stride[rf].GetTranslation().X);
    const double orig_pelvis_z = cs_stride[pelvis].GetTranslation().Z;

    FVioStrideWarpingNode sw;
    sw.pelvis_bone = pelvis;
    sw.left_thigh = lt; sw.left_calf = lc; sw.left_foot = lf;
    sw.right_thigh = rt; sw.right_calf = rc; sw.right_foot = rf;
    sw.actual_speed_cm_s = 450.0f;
    sw.anim_speed_cm_s = 300.0f;
    sw.Evaluate(skel, cs_stride);
    CHECK(std::fabs(sw.last_stride_scale - 1.5f) < 0.02f);
    const double new_stride = std::fabs(cs_stride[lf].GetTranslation().X - cs_stride[rf].GetTranslation().X);
    CHECK(new_stride > orig_stride * 1.35);
    CHECK(cs_stride[pelvis].GetTranslation().Z <= orig_pelvis_z + 0.1);
}

// ============================================================================
// 12. Wave 7 Track 7b: Predictive Foot Lock on 15Â° Ramp + 4-Effector Full-Body IK + 1280x720 Render
// ============================================================================
OOOVIO_TEST(Wave7_Track7_PredictiveFootLockAndFullBodyIK) {
    int32 pelvis, s1, s2, chest, lt, lc, lf, rt, rc, rf, lua, lfa, lh, rua, rfa, rh;
    FReferenceSkeleton skel = BuildHumanoidSkelW7B(pelvis, s1, s2, chest, lt, lc, lf, rt, rc, rf, lua, lfa, lh, rua, rfa, rh);

    // 1. World with a 15-degree sloped ramp collider (BVHMesh box)
    UWorld* world = NewObject<UWorld>();
    const double slope_rad = 15.0 * 3.14159265358979 / 180.0;
    const FQuat ramp_q(FVector(0.0, 1.0, 0.0), -slope_rad); // slopes upward along +X
    const FVector ramp_n = ramp_q.RotateVector(FVector(0.0, 0.0, 1.0)).GetSafeNormal();
    const FVector ramp_center = ramp_n * (-10.0); // top surface passes through origin
    {
        std::vector<GpuVertex> rcol_v;
        std::vector<uint32_t> rcol_i;
        BuildBoxW7B(300.f, 200.f, 10.f, 255, 255, 255, rcol_v, rcol_i);
        std::vector<BVHTriangle> btris;
        btris.reserve(rcol_i.size() / 3u);
        for (size_t t = 0; t + 2u < rcol_i.size(); t += 3u) {
            BVHTriangle bt{};
            std::memcpy(bt.v0, rcol_v[rcol_i[t + 0u]].pos, 12u);
            std::memcpy(bt.v1, rcol_v[rcol_i[t + 1u]].pos, 12u);
            std::memcpy(bt.v2, rcol_v[rcol_i[t + 2u]].pos, 12u);
            btris.push_back(bt);
        }
        auto rbvh = std::make_shared<BVHMesh>();
        rbvh->Build(std::move(btris));
        world->Collision.AddOrUpdateBody(Uuid7::Nil(), rbvh, FTransform(ramp_q, ramp_center, FVector::OneVector),
                                         true, 0xFFFFFFFFu, nullptr, nullptr);
    }

    TArray<FTransform> cs_pose;
    cs_pose.SetNum(skel.RefBonePose.Num());
    for (int32 i = 0; i < skel.RefBonePose.Num(); ++i) {
        int32 p = skel.GetParentIndex(i);
        cs_pose[i] = (p >= 0) ? (skel.RefBonePose[i] * cs_pose[p]) : skel.RefBonePose[i];
    }

    FVioPredictiveFootLockSolver foot_lock;
    for (int f = 0; f < 10; ++f) {
        TArray<FTransform> frame_cs = cs_pose;
        // Shift base feet slightly as if animated walk cycle had small drift
        frame_cs[lf].SetTranslation(frame_cs[lf].GetTranslation() + FVector(f * 0.4, 0.0, 1.0));
        frame_cs[rf].SetTranslation(frame_cs[rf].GetTranslation() + FVector(-f * 0.3, 0.0, 1.0));
        CHECK(foot_lock.Evaluate(world, FTransform::Identity, skel, frame_cs,
                                 pelvis, lt, lc, lf, rt, rc, rf, 1.0f / 60.0f, 15.0, 120.0));
        if (f == 9) cs_pose = frame_cs;
    }
    CHECK(foot_lock.max_slide_error_cm < 0.5);

    // 2. 4-Effector Full-Body IK (both feet locked on ramp + both hands reaching forward targets)
    const FVector lhand_tgt = cs_pose[lh].GetTranslation() + FVector(16.0, -8.0, 14.0);
    const FVector rhand_tgt = cs_pose[rh].GetTranslation() + FVector(18.0, 10.0, -6.0);
    const FVector lfoot_tgt = cs_pose[lf].GetTranslation();
    const FVector rfoot_tgt = cs_pose[rf].GetTranslation();

    FVioFullBodyIKSolver fbik;
    std::vector<FVioFbikEffector> effs(4);
    effs[0].bone_index = lf; effs[0].target_cs = lfoot_tgt; effs[0].pos_weight = 2.0f;
    effs[1].bone_index = rf; effs[1].target_cs = rfoot_tgt; effs[1].pos_weight = 2.0f;
    effs[2].bone_index = lh; effs[2].target_cs = lhand_tgt; effs[2].pos_weight = 1.0f;
    effs[3].bone_index = rh; effs[3].target_cs = rhand_tgt; effs[3].pos_weight = 1.0f;

    FVioFbikResult res = fbik.Solve(skel, cs_pose, effs, pelvis, 24, 0.12, 0.2);
    CHECK(res.max_position_error_cm < 1.0);

    // 3. Render 1280x720 3D visualization of sloped ramp + FBIK articulated rig + effector target spheres
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave7_Track7_PredictiveFootLockAndFullBodyIK");
    auto dev = ooovio_test::CreatePlatformTestRHIDevice();
    CHECK(dev != nullptr);
    CHECK(dev->Initialize(1280, 720, true, nullptr));

    std::vector<GpuVertex> floor_v, ramp_v, skel_v, joint_v, tgt_v;
    std::vector<uint32_t> floor_i, ramp_i, skel_i, joint_i, tgt_i;
    BuildBoxW7B(600.f, 600.f, 6.f, 74, 80, 92, floor_v, floor_i);
    BuildBoxW7B(220.f, 150.f, 10.f, 138, 152, 174, ramp_v, ramp_i);
    BuildSphereW7B(6.0f, 12, 18, 245, 200, 65, joint_v, joint_i);
    BuildSphereW7B(9.5f, 14, 20, 60, 235, 210, tgt_v, tgt_i);

    for (int32 i = 1; i < cs_pose.Num(); ++i) {
        int32 p = skel.GetParentIndex(i);
        if (p < 0) continue;
        AppendBonePrismW7B(cs_pose[p].GetTranslation(), cs_pose[i].GetTranslation(), 4.2f, 225, 110, 68, skel_v, skel_i);
    }

    const Uuid7 m_fl = Uuid7::New(), m_rmp = Uuid7::New(), m_sk = Uuid7::New(), m_jt = Uuid7::New(), m_tg = Uuid7::New();
    CHECK(dev->UploadStaticMesh(m_fl, floor_v.data(), static_cast<uint32_t>(floor_v.size()), floor_i.data(), static_cast<uint32_t>(floor_i.size()), 1));
    CHECK(dev->UploadStaticMesh(m_rmp, ramp_v.data(), static_cast<uint32_t>(ramp_v.size()), ramp_i.data(), static_cast<uint32_t>(ramp_i.size()), 1));
    CHECK(dev->UploadStaticMesh(m_sk, skel_v.data(), static_cast<uint32_t>(skel_v.size()), skel_i.data(), static_cast<uint32_t>(skel_i.size()), 1));
    CHECK(dev->UploadStaticMesh(m_jt, joint_v.data(), static_cast<uint32_t>(joint_v.size()), joint_i.data(), static_cast<uint32_t>(joint_i.size()), 1));
    CHECK(dev->UploadStaticMesh(m_tg, tgt_v.data(), static_cast<uint32_t>(tgt_v.size()), tgt_i.data(), static_cast<uint32_t>(tgt_i.size()), 1));

    GpuFrameConstants frame = MakeStudioFrameW7B(FVector(180.0, -310.0, 175.0), FVector(10.0, 0.0, 92.0), 1280.0f / 720.0f);
    std::vector<RenderDrawItem> draws;
    auto pushXf = [&](Uuid7 mid, const FTransform& xf, float rough, float metal, float r = 1.f, float g = 1.f, float b = 1.f) {
        RenderDrawItem d{};
        d.mesh_id = mid;
        d.uniforms.model = MakeModelMatrix(xf);
        d.uniforms.base_color[0] = r; d.uniforms.base_color[1] = g; d.uniforms.base_color[2] = b; d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = rough; d.uniforms.material_params[1] = metal;
        d.uniforms.material_flags[3] = 1.0f;
        d.bound_origin[0] = static_cast<float>(xf.GetTranslation().X);
        d.bound_origin[1] = static_cast<float>(xf.GetTranslation().Y);
        d.bound_origin[2] = static_cast<float>(xf.GetTranslation().Z);
        d.bound_radius = 400.f;
        draws.push_back(d);
    };
    pushXf(m_fl,  FTransform(FQuat::Identity, FVector(0, 0, -68), FVector::OneVector), 0.78f, 0.05f);
    pushXf(m_rmp, FTransform(ramp_q, ramp_center, FVector::OneVector), 0.52f, 0.15f);
    pushXf(m_sk,  FTransform::Identity, 0.36f, 0.35f);
    for (int32 i = 0; i < cs_pose.Num(); ++i) {
        pushXf(m_jt, FTransform(FQuat::Identity, cs_pose[i].GetTranslation(), FVector::OneVector), 0.25f, 0.65f);
    }
    for (const auto& e : effs) {
        pushXf(m_tg, FTransform(FQuat::Identity, e.target_cs, FVector::OneVector), 0.2f, 0.1f, 1.3f, 1.5f, 1.4f);
    }

    CHECK(dev->RenderFrameAAA(frame, {}, draws, {}, {}, nullptr));
    const std::string png_out = std::string(kWave7ArtifactDirB) + "/wave7_track7_motion_warping_fbik.png";
    CHECK(dev->SaveLastFramePNG(png_out));
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 12000u);
    dev->Shutdown();
}

// ============================================================================
// 13. Wave 7 Track 8a: Spatial Interest Grid + Quantized Transform Delta Codec
// ============================================================================
OOOVIO_TEST(Wave7_Track8_SpatialInterestGridAndQuantizedDelta) {
    FVioSpatialInterestGrid grid(1000.0);
    const Uuid7 client_id = Uuid7::New();
    const Uuid7 boss_id = Uuid7::New();
    grid.UpdateActor(boss_id, FVector(9500.0, 9500.0, 0.0), FVector::ZeroVector, true, 2.0f);

    for (int i = 0; i < 500; ++i) {
        const double x = ((i * 733) % 20000) - 10000.0;
        const double y = ((i * 1291) % 20000) - 10000.0;
        grid.UpdateActor(Uuid7::New(), FVector(x, y, 0.0), FVector(50.0, 0.0, 0.0), false, 1.0f);
    }
    CHECK_EQ(grid.ActorCount(), 501u);

    auto q1 = grid.QueryRelevantActors(client_id, FVector::ZeroVector, 2000.0, 64u);
    CHECK(q1.bandwidth_savings_pct > 85.0);
    bool has_boss = std::find(q1.relevant_actors.begin(), q1.relevant_actors.end(), boss_id) != q1.relevant_actors.end();
    CHECK(has_boss);

    auto q2 = grid.QueryRelevantActors(client_id, FVector(4500.0, 0.0, 0.0), 2000.0, 64u);
    CHECK(!q2.entered_actors.empty());
    CHECK(!q2.exited_actors.empty());

    // Quantized Transform + Velocity Delta Codec
    const FTransform base_xf(FQuat::Identity, FVector(100.0, 200.0, 50.0), FVector::OneVector);
    {
        FNetBitWriter w;
        auto st = FVioQuantizedTransformDelta::Encode(base_xf, base_xf, FVector::ZeroVector, w);
        CHECK(st.compression_ratio > 10.0);
        FNetBitReader r(w.GetBuffer().data(), w.GetNumBits());
        FTransform dec_xf; FVector dec_v;
        CHECK(FVioQuantizedTransformDelta::Decode(base_xf, r, dec_xf, dec_v));
        CHECK((dec_xf.GetTranslation() - base_xf.GetTranslation()).Size() < 1e-3);
    }
    {
        const FTransform cur_xf(FRotator(5.0, 22.5, -3.0).Quaternion(), FVector(118.75, 209.25, 51.5), FVector::OneVector);
        const FVector vel(340.0, -125.0, 18.0);
        FNetBitWriter w;
        auto st = FVioQuantizedTransformDelta::Encode(base_xf, cur_xf, vel, w);
        CHECK(st.compression_ratio >= 3.0);
        FNetBitReader r(w.GetBuffer().data(), w.GetNumBits());
        FTransform dec_xf; FVector dec_v;
        CHECK(FVioQuantizedTransformDelta::Decode(base_xf, r, dec_xf, dec_v));
        CHECK((dec_xf.GetTranslation() - cur_xf.GetTranslation()).Size() < 0.5);
        CHECK((dec_v - vel).Size() < 2.0);
        const FQuat qa = dec_xf.GetRotation();
        const FQuat qb = cur_xf.GetRotation();
        double dot_q = std::fabs(qa.X * qb.X + qa.Y * qb.Y + qa.Z * qb.Z + qa.W * qb.W);
        double ang_deg = 2.0 * std::acos(std::clamp(dot_q, 0.0, 1.0)) * (180.0 / 3.14159265358979);
        CHECK(ang_deg < 0.3);
    }
}

// ============================================================================
// 14. Wave 7 Track 8b: Server Rewind Lag-Compensated Hitscan
// ============================================================================
OOOVIO_TEST(Wave7_Track8_LagCompensatedHitscanRewind) {
    FVioLagCompensatedHitscan lc(0.6);
    const Uuid7 attacker = Uuid7::New();
    const Uuid7 target = Uuid7::New();
    for (int i = 0; i <= 25; ++i) {
        const double t = 0.5 + i * 0.02; // 0.50 .. 1.00s
        FVioHitboxSnapshot s{};
        s.timestamp_s = t;
        const double y = 600.0 * t;
        s.capsule_base = FVector(1000.0, y, 0.0);
        s.capsule_top  = FVector(1000.0, y, 180.0);
        s.radius_cm = 35.0;
        s.head_center = FVector(1000.0, y, 165.0);
        s.head_radius_cm = 18.0;
        lc.RecordSnapshot(target, s);
    }

    // Aim at where the target's head was at t = 0.80s (y = 480 cm) when server_time = 1.0s
    const FVector origin(0.0, 480.0, 165.0);
    const FVector dir(1.0, 0.0, 0.0);
    auto miss = lc.EvaluateRewoundHitscan(attacker, origin, dir, 5000.0, 1.0, 0.0, 0.0);
    CHECK(!miss.hit);

    auto head = lc.EvaluateRewoundHitscan(attacker, origin, dir, 5000.0, 1.0, 0.15, 0.05);
    CHECK(head.hit);
    CHECK(head.headshot);
    CHECK(head.target_id == target);
    CHECK(std::fabs(head.rewind_time_s - 0.80) < 1e-4);
    CHECK(std::fabs(head.hit_distance_cm - 982.0) < 1.0);

    auto body = lc.EvaluateRewoundHitscan(attacker, FVector(0.0, 480.0, 100.0), dir, 5000.0, 1.0, 0.15, 0.05);
    CHECK(body.hit);
    CHECK(!body.headshot);
    CHECK(std::fabs(body.hit_distance_cm - 965.0) < 1.0);
}

// ============================================================================
// 15. Wave 7 Track 8c: 4 New Wave 7 MCP Tools & Exact 114 Tool Count
// ============================================================================
OOOVIO_TEST(Wave7_Track8_NewMcpToolsAnd114Count) {
    McpServer srv;
    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 480;
    cfg.height = 270;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    // Verify 120 tools
    TSharedPtr<FJsonObject> tl;
    {
        auto r = TJsonReaderFactory<>::Create(FString(srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":1,"method":"tools/list"})")));
        CHECK(FJsonSerializer::Deserialize(r, tl) && tl.IsValid());
    }
    const TSharedPtr<FJsonObject>* res_obj = nullptr;
    const TArray<TSharedPtr<FJsonValue>>* tools = nullptr;
    CHECK(tl->TryGetObjectField(TEXT("result"), res_obj) && (*res_obj)->TryGetArrayField(TEXT("tools"), tools));
    CHECK_EQ(tools->Num(), 120);

    // 1. gi_inspect_radiance_cache
    auto gi = CallMcpW7(srv, 2, "gi_inspect_radiance_cache", R"({"voxel_size_cm":25,"cell_size_cm":60,"upload_to_gpu":true})");
    CHECK(gi.IsValid());
    double bricks = 0, probes = 0;
    CHECK(gi->TryGetNumberField(TEXT("active_bricks"), bricks) && bricks >= 1.0);
    CHECK(gi->TryGetNumberField(TEXT("probe_count"), probes) && probes >= 1.0);

    // 2. anim_configure_locomotion_warping
    auto an = CallMcpW7(srv, 3, "anim_configure_locomotion_warping",
                        R"({"locomotion_angle_deg":40,"actual_speed_cm_s":420,"anim_speed_cm_s":300,"enable_foot_lock":true,"enable_fbik":true})");
    CHECK(an.IsValid());
    double ow_deg = 0, s_scale = 0, fb_err = 99;
    CHECK(an->TryGetNumberField(TEXT("applied_orientation_warp_deg"), ow_deg) && std::fabs(ow_deg - 40.0) < 0.2);
    CHECK(an->TryGetNumberField(TEXT("stride_scale"), s_scale) && std::fabs(s_scale - 1.4) < 0.05);
    CHECK(an->TryGetNumberField(TEXT("fbik_max_error_cm"), fb_err) && fb_err < 1.0);

    // 3. net_run_lag_compensated_test
    auto nt = CallMcpW7(srv, 4, "net_run_lag_compensated_test",
                        R"({"target_speed_cm_s":600,"rtt_ms":150,"interp_ms":50,"actor_count":250})");
    CHECK(nt.IsValid());
    bool unrew = true, rew = false, hs = false;
    double bw_save = 0, d_ratio = 0;
    CHECK(nt->TryGetBoolField(TEXT("unrewound_hit"), unrew) && !unrew);
    CHECK(nt->TryGetBoolField(TEXT("rewound_hit"), rew) && rew);
    CHECK(nt->TryGetBoolField(TEXT("rewound_headshot"), hs) && hs);
    CHECK(nt->TryGetNumberField(TEXT("bandwidth_savings_pct"), bw_save) && bw_save > 70.0);
    CHECK(nt->TryGetNumberField(TEXT("delta_compression_ratio"), d_ratio) && d_ratio >= 2.5);

    // 4. render_capture_gbuffer_views
    if (ooovio_test::HasLivePlatformGpu()) {
        auto gb = CallMcpW7(srv, 5, "render_capture_gbuffer_views", R"({"render_first":true,"include_base64":false})");
        CHECK(gb.IsValid());
        double gw = 0, gh = 0;
        CHECK(gb->TryGetNumberField(TEXT("width"), gw) && gw == 480.0);
        CHECK(gb->TryGetNumberField(TEXT("height"), gh) && gh == 270.0);
    } else if (ooovio_test::RequireLiveGpu()) {
        CHECK(false);
    }

    srv.Shutdown();
}

// ============================================================================
// 16. Wave 7 Track 8d: 2x2 Diagnostic G-Buffer Contact Sheet (1280x720 PNG)
// ============================================================================
OOOVIO_TEST(Wave7_Track8_GBufferContactSheetCapture) {
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave7_Track8_GBufferContactSheetCapture");
    McpServer srv;
    McpServerConfig cfg;
    cfg.headless = true;
    cfg.width = 1280;
    cfg.height = 720;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    // Frame camera over a colorful multi-depth scene with a fast-moving hero actor for vivid velocity vectors
    CHECK(CallMcpW7(srv, 1, "camera_set_view",
                    R"({"location":[-460,-280,240],"look_at":[80,0,75],"fov":50})").IsValid());
    CHECK(CallMcpW7(srv, 2, "actor_spawn",
                    R"({"kind":"static_mesh","shape":"sphere","size_cm":120,"location":[40,-120,65],"color":[0.92,0.28,0.22,1.0],"roughness":0.25,"metallic":0.2})").IsValid());
    CHECK(CallMcpW7(srv, 3, "actor_spawn",
                    R"({"kind":"static_mesh","shape":"cylinder","size_cm":130,"location":[180,120,90],"color":[0.20,0.72,0.88,1.0],"roughness":0.30,"metallic":0.6})").IsValid());
    auto mover = CallMcpW7(srv, 4, "actor_spawn",
                           R"({"kind":"static_mesh","shape":"box","size_cm":110,"location":[-40,80,85],"color":[0.96,0.74,0.18,1.0],"roughness":0.32,"metallic":0.4})");
    CHECK(mover.IsValid());
    FString mover_id;
    CHECK(mover->TryGetStringField(TEXT("actor_id"), mover_id) && !mover_id.IsEmpty());

    // Render frame 1, then move the hero box significantly so frame 2 has strong per-object motion vectors!
    CHECK(CallMcpW7(srv, 5, "render_frame_and_capture", R"({})").IsValid());
    CHECK(CallMcpW7(srv, 6, "actor_set_transform",
                    "{\"actor_id\":\"" + mover_id.Std() + "\",\"location\":[30,150,110],\"rotation\":[0,25,0]}").IsValid());

    const std::string png_out = std::string(kWave7ArtifactDirB) + "/wave7_track8_gbuffer_contact_sheet.png";
    auto cap = CallMcpW7(srv, 7, "render_capture_gbuffer_views",
                         "{\"output_path\":\"" + png_out + "\",\"render_first\":true}");
    CHECK(cap.IsValid());
    CHECK(fs::exists(png_out) && fs::file_size(png_out) > 20000u);

    // Verify all 4 quadrants have non-trivial visual variance
    std::vector<uint8_t> rgba;
    int w = 0, h = 0;
    CHECK(srv.GetRenderer()->Device()->ReadbackGBufferContactSheetRGBA8(rgba, w, h));
    CHECK_EQ(w, 1280);
    CHECK_EQ(h, 720);
    auto quadVariance = [&](int x0, int y0, int x1, int y1) -> double {
        double sum = 0.0, sum2 = 0.0;
        int n = 0;
        for (int y = y0; y < y1; y += 4) {
            for (int x = x0; x < x1; x += 4) {
                const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
                double v = 0.3 * rgba[idx] + 0.59 * rgba[idx + 1] + 0.11 * rgba[idx + 2];
                sum += v; sum2 += v * v; ++n;
            }
        }
        double mu = sum / std::max(1, n);
        return std::max(0.0, sum2 / std::max(1, n) - mu * mu);
    };
    CHECK(quadVariance(20, 20, 620, 340) > 20.0);    // Color
    CHECK(quadVariance(660, 20, 1260, 340) > 20.0);  // Normals
    CHECK(quadVariance(20, 380, 620, 700) > 20.0);   // Depth
    CHECK(quadVariance(660, 380, 1260, 700) > 1.0);  // Velocity

    srv.Shutdown();
}
