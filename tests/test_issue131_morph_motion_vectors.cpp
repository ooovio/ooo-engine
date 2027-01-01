#include "test_framework.h"
#include "test_platform_helpers.h"

#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ue/Components/SkeletalMeshComponent.h"
#include "ue/Engine/World.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace ooo;

namespace {

struct ScopedCvarInt131 {
    const char* name = nullptr;
    int prev = 0;
    bool had = false;
    ScopedCvarInt131(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
            prev = cv->GetInt();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarInt131() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

GpuMat4 MakeIdentityMat131() {
    GpuMat4 m{};
    m.m[0] = m.m[5] = m.m[10] = m.m[15] = 1.0f;
    return m;
}

GpuMat4 MakeTranslateMat131(float tx, float ty, float tz) {
    GpuMat4 m = MakeIdentityMat131();
    m.m[12] = tx;
    m.m[13] = ty;
    m.m[14] = tz;
    return m;
}

GpuMat4 MulMat131(const GpuMat4& a, const GpuMat4& b) {
    GpuMat4 r{};
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) s += a.m[k * 4 + row] * b.m[c * 4 + k];
            r.m[c * 4 + row] = s;
        }
    }
    return r;
}

GpuMat4 MakeLookAtZUp131(const FVector& eye, const FVector& tgt) {
    FVector fwd = (tgt - eye).GetSafeNormal();
    FVector right = FVector::CrossProduct(fwd, FVector(0.0, 0.0, 1.0)).GetSafeNormal();
    if (right.SizeSquared() < 1e-8) right = FVector(1.0, 0.0, 0.0);
    FVector up = FVector::CrossProduct(right, fwd).GetSafeNormal();
    GpuMat4 m{};
    m.m[0] = static_cast<float>(right.X); m.m[4] = static_cast<float>(right.Y); m.m[8]  = static_cast<float>(right.Z);
    m.m[1] = static_cast<float>(up.X);    m.m[5] = static_cast<float>(up.Y);    m.m[9]  = static_cast<float>(up.Z);
    m.m[2] = static_cast<float>(-fwd.X);  m.m[6] = static_cast<float>(-fwd.Y);  m.m[10] = static_cast<float>(-fwd.Z);
    m.m[12] = static_cast<float>(-FVector::DotProduct(right, eye));
    m.m[13] = static_cast<float>(-FVector::DotProduct(up, eye));
    m.m[14] = static_cast<float>(FVector::DotProduct(fwd, eye));
    m.m[15] = 1.0f;
    return m;
}

GpuMat4 MakePersp131(float fov_deg, float aspect, float zn, float zf) {
    const float f = 1.0f / std::tan(fov_deg * 0.5f * 3.1415926535f / 180.0f);
    GpuMat4 m{};
    m.m[0] = f / aspect;
    m.m[5] = f;
    m.m[10] = zf / (zn - zf);
    m.m[11] = -1.0f;
    m.m[14] = (zf * zn) / (zn - zf);
    return m;
}

// Build a front-facing quad in the X-Z plane facing -Y (toward camera at Y = -320).
void BuildFrontFacingPanel131(float x0, float x1, float z0, float z1,
                              std::vector<GpuSkinVertex>& out_v,
                              std::vector<uint32_t>& out_i) {
    out_v.clear();
    out_i.clear();
    const float xs[4] = {x0, x1, x1, x0};
    const float zs[4] = {z0, z0, z1, z1};
    const float us[4] = {0.f, 1.f, 1.f, 0.f};
    const float vs[4] = {1.f, 1.f, 0.f, 0.f};
    for (uint32_t i = 0; i < 4; ++i) {
        GpuSkinVertex sv{};
        sv.pos[0] = xs[i];
        sv.pos[1] = 0.0f;
        sv.pos[2] = zs[i];
        sv.source_vertex_id = i;
        sv.normal[0] = 0;
        sv.normal[1] = -32767;
        sv.normal[2] = 0;
        sv.normal[3] = 0;
        sv.u = us[i];
        sv.v = vs[i];
        sv.color[0] = 220; sv.color[1] = 220; sv.color[2] = 220; sv.color[3] = 255;
        sv.bone_indices[0] = 0u;
        sv.bone_weights[0] = 255u;
        out_v.push_back(sv);
    }
    // Front-facing when viewed from -Y looking toward +Y
    out_i = {0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2};
}

struct HalfVelStats131 {
    int nonzero_px = 0;
    double sum_vx = 0.0;
    double sum_vy = 0.0;
    float max_mag = 0.0f;
    float mean_vx() const { return nonzero_px > 0 ? static_cast<float>(sum_vx / nonzero_px) : 0.0f; }
    float mean_vy() const { return nonzero_px > 0 ? static_cast<float>(sum_vy / nonzero_px) : 0.0f; }
};

HalfVelStats131 MeasureVelRegion131(const std::vector<float>& vel_rg, int vw, int vh, int x0, int x1) {
    HalfVelStats131 s{};
    x0 = std::clamp(x0, 0, vw);
    x1 = std::clamp(x1, 0, vw);
    for (int y = 0; y < vh; ++y) {
        for (int x = x0; x < x1; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(vw) + static_cast<size_t>(x)) * 2u;
            const float vx = vel_rg[idx + 0u];
            const float vy = vel_rg[idx + 1u];
            const float mag = std::hypot(vx, vy);
            if (mag > s.max_mag) s.max_mag = mag;
            if (mag > 0.002f) {
                s.nonzero_px++;
                s.sum_vx += vx;
                s.sum_vy += vy;
            }
        }
    }
    return s;
}

GpuFrameConstants MakeStaticFrame131(int w, int h) {
    GpuFrameConstants fc{};
    const FVector eye(0.0, -320.0, 20.0);
    const FVector tgt(0.0, 0.0, 20.0);
    fc.view_proj = MulMat131(MakePersp131(55.0f, static_cast<float>(w) / static_cast<float>(h), 5.0f, 10000.0f),
                             MakeLookAtZUp131(eye, tgt));
    fc.prev_view_proj = fc.view_proj;
    fc.camera_pos[0] = static_cast<float>(eye.X);
    fc.camera_pos[1] = static_cast<float>(eye.Y);
    fc.camera_pos[2] = static_cast<float>(eye.Z);
    fc.sun_dir[0] = 0.25f; fc.sun_dir[1] = -0.8f; fc.sun_dir[2] = 0.55f; fc.sun_dir[3] = 2.5f;
    fc.sun_color[0] = fc.sun_color[1] = fc.sun_color[2] = fc.sun_color[3] = 1.0f;
    fc.sky_color[0] = 0.45f; fc.sky_color[1] = 0.65f; fc.sky_color[2] = 0.9f;
    fc.scene_tint[0] = fc.scene_tint[1] = fc.scene_tint[2] = fc.scene_tint[3] = 1.0f;
    // Zero temporal jitter
    fc.jitter_params[0] = 0.0f;
    fc.jitter_params[1] = 0.0f;
    fc.jitter_params[2] = 0.0f;
    fc.jitter_params[3] = 0.0f;
    return fc;
}

USkeletalMesh* BuildPanelSkeletalMesh131(UWorld* world, float x0, float x1, float z0, float z1, float morph_lift_z) {
    auto* mesh = NewObject<USkeletalMesh>(world);
    FMeshBoneInfo root{};
    root.Name = FName(TEXT("Root"));
    root.ParentIndex = INDEX_NONE;
    mesh->RefSkeleton.RefBoneInfo.Add(root);
    mesh->RefSkeleton.RefBonePose.Add(FTransform::Identity);

    const float xs[4] = {x0, x1, x1, x0};
    const float zs[4] = {z0, z0, z1, z1};
    const float us[4] = {0.f, 1.f, 1.f, 0.f};
    const float vs[4] = {1.f, 1.f, 0.f, 0.f};
    for (uint32 i = 0; i < 4; ++i) {
        mesh->BasePositions.Add(FVector3f(xs[i], 0.0f, zs[i]));
        mesh->BaseNormals.Add(FVector3f(0.0f, -1.0f, 0.0f));
        mesh->BaseTangents.Add(FVector3f(1.0f, 0.0f, 0.0f));
        mesh->BaseUVs.Add(FVector2f(us[i], vs[i]));
        mesh->BaseColors.Add(FColor(220, 220, 220, 255));
        mesh->SourceVertexIds.Add(i);
        FSkinVertexInfluence inf{};
        inf.BoneIndices[0] = 0;
        inf.BoneWeights[0] = 255;
        mesh->SkinInfluences.Add(inf);
    }
    const uint32 idx[] = {0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2};
    for (uint32 v : idx) mesh->Indices.Add(v);
    mesh->Bounds = FBox(FVector(x0, -10.0, z0), FVector(x1, 10.0, z1 + std::max(0.0f, morph_lift_z)));

    auto* mt = NewObject<UMorphTarget>(mesh, FName(TEXT("Lift")));
    FMorphTargetLODModel lod{};
    lod.NumBaseMeshVerts = 4;
    for (uint32 i = 0; i < 4; ++i) {
        FMorphTargetDelta d{};
        d.PositionDelta = FVector3f(0.0f, 0.0f, morph_lift_z);
        d.TangentZDelta = FVector3f(0.0f, 0.0f, 0.0f);
        d.SourceIdx = i;
        lod.Vertices.Add(d);
    }
    mt->MorphLODModels.Add(lod);
    mesh->MorphTargets.Add(mt);
    return mesh;
}

} // namespace

OOO_TEST(Issue131_MorphOnlyVsBoneVelocityParity_Metal) {
    if (!ooo_test::HasLivePlatformGpu()) {
        if (ooo_test::RequireLiveGpu()) CHECK(false);
        return;
    }

    auto dev = ooo_test::CreatePlatformTestRHIDevice();
    CHECK(dev != nullptr);
    const int W = 320, H = 180;
    CHECK(dev->Initialize(W, H, true, nullptr));

    // Left panel: morph-driven; Right panel: bone-driven (identical front-facing single-bone panels)
    std::vector<GpuSkinVertex> left_v, right_v;
    std::vector<uint32_t> left_i, right_i;
    BuildFrontFacingPanel131(-100.f, -20.f, -30.f, 40.f, left_v, left_i);
    BuildFrontFacingPanel131(20.f, 100.f, -30.f, 40.f, right_v, right_i);

    const Uuid7 left_asset = Uuid7::New(), right_asset = Uuid7::New();
    const Uuid7 left_inst = Uuid7::New(), right_inst = Uuid7::New();
    CHECK(dev->UploadSkinnedAsset(left_asset, left_v.data(), static_cast<uint32_t>(left_v.size()),
                                  left_i.data(), static_cast<uint32_t>(left_i.size())));
    CHECK(dev->UploadSkinnedAsset(right_asset, right_v.data(), static_cast<uint32_t>(right_v.size()),
                                  right_i.data(), static_cast<uint32_t>(right_i.size())));

    const GpuFrameConstants fc = MakeStaticFrame131(W, H);
    const GpuMat4 ident = MakeIdentityMat131();
    const GpuMat4 raised_bone = MakeTranslateMat131(0.0f, 0.0f, 30.0f);

    std::vector<GpuMorphDelta> lift_deltas(4);
    for (uint32_t i = 0; i < 4; ++i) {
        lift_deltas[i].pos_delta[0] = 0.0f;
        lift_deltas[i].pos_delta[1] = 0.0f;
        lift_deltas[i].pos_delta[2] = 30.0f;
        lift_deltas[i].source_vertex_id = i;
        lift_deltas[i].weight = 1.0f;
    }

    auto makeDraw = [&](const Uuid7& inst_id, uint32_t vcnt, uint32_t icnt, uint32_t pick_id) {
        RenderDrawItem di{};
        di.mesh_id = inst_id;
        di.vertex_count = vcnt;
        di.index_count = icnt;
        di.uniforms.model = ident;
        di.prev_model = ident;
        di.has_prev_model = false; // Stationary component transform!
        di.has_skinned_prev_pos = true;
        di.uniforms.base_color[0] = 0.85f; di.uniforms.base_color[1] = 0.85f;
        di.uniforms.base_color[2] = 0.85f; di.uniforms.base_color[3] = 1.0f;
        di.uniforms.material_params[0] = 0.5f;
        di.uniforms.material_flags[3] = 1.0f;
        di.actor_pick_id = pick_id;
        return di;
    };

    const std::vector<RenderDrawItem> draws = {
        makeDraw(left_inst, static_cast<uint32_t>(left_v.size()), static_cast<uint32_t>(left_i.size()), 11u),
        makeDraw(right_inst, static_cast<uint32_t>(right_v.size()), static_cast<uint32_t>(right_i.size()), 12u)
    };

    auto runStep = [&](bool morph_raised, bool bone_raised, HalfVelStats131& out_left, HalfVelStats131& out_right) {
        GpuSkinDispatchItem sd_l{};
        sd_l.asset_id = left_asset;
        sd_l.instance_mesh_id = left_inst;
        sd_l.vertex_count = static_cast<uint32_t>(left_v.size());
        sd_l.bone_matrices = &ident;
        sd_l.bone_count = 1u;
        sd_l.morph_deltas = morph_raised ? lift_deltas.data() : nullptr;
        sd_l.morph_delta_count = morph_raised ? static_cast<uint32_t>(lift_deltas.size()) : 0u;

        GpuSkinDispatchItem sd_r{};
        sd_r.asset_id = right_asset;
        sd_r.instance_mesh_id = right_inst;
        sd_r.vertex_count = static_cast<uint32_t>(right_v.size());
        sd_r.bone_matrices = bone_raised ? &raised_bone : &ident;
        sd_r.bone_count = 1u;

        CHECK(dev->RenderFrameAAA(fc, {sd_l, sd_r}, draws, {}, {}, nullptr));
        std::vector<float> vel_rg;
        int vw = 0, vh = 0;
        CHECK(dev->ReadbackVelocityBufferRG16F(vel_rg, vw, vh));
        CHECK(vw == W && vh == H);
        out_left = MeasureVelRegion131(vel_rg, vw, vh, 0, vw / 2);
        out_right = MeasureVelRegion131(vel_rg, vw, vh, vw / 2, vw);
    };

    HalfVelStats131 l0{}, r0{}, l1{}, r1{}, l2{}, r2{}, l3{}, r3{};
    // Step 0: Neutral (initial visibility -> zero velocity spike)
    runStep(false, false, l0, r0);
    CHECK(l0.max_mag < 0.002f);
    CHECK(r0.max_mag < 0.002f);

    // Step 1: Raised (+30cm Z upward -> matching nonzero velocity on BOTH morph and bone panels)
    runStep(true, true, l1, r1);
    CHECK(l1.nonzero_px > 200);
    CHECK(r1.nonzero_px > 200);
    CHECK(std::fabs(l1.mean_vy()) > 0.02f);
    CHECK(std::fabs(r1.mean_vy()) > 0.02f);
    CHECK((l1.mean_vy() * r1.mean_vy()) > 0.0f); // Same direction!
    CHECK(std::fabs(l1.mean_vy() - r1.mean_vy()) < 0.005f);
    CHECK(std::fabs(l1.mean_vx() - r1.mean_vx()) < 0.005f);

    // Step 2: Held (stationary raised -> zero velocity on BOTH panels)
    runStep(true, true, l2, r2);
    CHECK(l2.max_mag < 0.002f);
    CHECK(r2.max_mag < 0.002f);

    // Step 3: Return to neutral (-30cm Z downward -> matching opposite-sign velocity on BOTH panels)
    runStep(false, false, l3, r3);
    CHECK(l3.nonzero_px > 200);
    CHECK(r3.nonzero_px > 200);
    CHECK(std::fabs(l3.mean_vy()) > 0.02f);
    CHECK((l3.mean_vy() * l1.mean_vy()) < 0.0f); // Opposite sign!
    CHECK((l3.mean_vy() * r3.mean_vy()) > 0.0f); // Matching direction!
    CHECK(std::fabs(l3.mean_vy() - r3.mean_vy()) < 0.005f);

    dev->Shutdown();
}

OOO_TEST(Issue131_CombinedBonePlusMorph_VisibilityGap_AssetSwap_Metal) {
    if (!ooo_test::HasLivePlatformGpu()) {
        if (ooo_test::RequireLiveGpu()) CHECK(false);
        return;
    }

    auto dev = ooo_test::CreatePlatformTestRHIDevice();
    CHECK(dev != nullptr);
    const int W = 320, H = 180;
    CHECK(dev->Initialize(W, H, true, nullptr));

    std::vector<GpuSkinVertex> left_v, right_v, alt_v;
    std::vector<uint32_t> left_i, right_i, alt_i;
    BuildFrontFacingPanel131(-100.f, -20.f, -30.f, 40.f, left_v, left_i);
    BuildFrontFacingPanel131(20.f, 100.f, -30.f, 40.f, right_v, right_i);
    BuildFrontFacingPanel131(-100.f, -20.f, 0.f, 70.f, alt_v, alt_i);

    const Uuid7 left_asset = Uuid7::New(), right_asset = Uuid7::New(), alt_asset = Uuid7::New();
    const Uuid7 left_inst = Uuid7::New(), right_inst = Uuid7::New();
    CHECK(dev->UploadSkinnedAsset(left_asset, left_v.data(), static_cast<uint32_t>(left_v.size()),
                                  left_i.data(), static_cast<uint32_t>(left_i.size())));
    CHECK(dev->UploadSkinnedAsset(right_asset, right_v.data(), static_cast<uint32_t>(right_v.size()),
                                  right_i.data(), static_cast<uint32_t>(right_i.size())));
    CHECK(dev->UploadSkinnedAsset(alt_asset, alt_v.data(), static_cast<uint32_t>(alt_v.size()),
                                  alt_i.data(), static_cast<uint32_t>(alt_i.size())));

    const GpuFrameConstants fc = MakeStaticFrame131(W, H);
    const GpuMat4 ident = MakeIdentityMat131();
    const GpuMat4 half_bone = MakeTranslateMat131(0.0f, 0.0f, 15.0f);
    const GpuMat4 full_bone = MakeTranslateMat131(0.0f, 0.0f, 30.0f);

    std::vector<GpuMorphDelta> half_deltas(4);
    for (uint32_t i = 0; i < 4; ++i) {
        half_deltas[i].pos_delta[2] = 15.0f;
        half_deltas[i].source_vertex_id = i;
        half_deltas[i].weight = 1.0f;
    }

    auto makeDraw = [&](const Uuid7& inst_id, uint32_t vcnt, uint32_t icnt, uint32_t pick_id) {
        RenderDrawItem di{};
        di.mesh_id = inst_id;
        di.vertex_count = vcnt;
        di.index_count = icnt;
        di.uniforms.model = ident;
        di.prev_model = ident;
        di.has_prev_model = false;
        di.has_skinned_prev_pos = true;
        di.uniforms.base_color[0] = 0.85f; di.uniforms.base_color[1] = 0.85f;
        di.uniforms.base_color[2] = 0.85f; di.uniforms.base_color[3] = 1.0f;
        di.uniforms.material_params[0] = 0.5f;
        di.uniforms.material_flags[3] = 1.0f;
        di.actor_pick_id = pick_id;
        return di;
    };

    const std::vector<RenderDrawItem> both_draws = {
        makeDraw(left_inst, 4u, static_cast<uint32_t>(left_i.size()), 21u),
        makeDraw(right_inst, 4u, static_cast<uint32_t>(right_i.size()), 22u)
    };

    // Frame 0: Neutral
    {
        GpuSkinDispatchItem sdl{left_asset, left_inst, 4u, &ident, nullptr, 1u, nullptr, 0u, false};
        GpuSkinDispatchItem sdr{right_asset, right_inst, 4u, &ident, nullptr, 1u, nullptr, 0u, false};
        CHECK(dev->RenderFrameAAA(fc, {sdl, sdr}, both_draws, {}, {}, nullptr));
    }

    // Frame 1: Combined +15cm bone + +15cm morph on left == +30cm bone on right!
    {
        GpuSkinDispatchItem sdl{left_asset, left_inst, 4u, &half_bone, nullptr, 1u,
                                half_deltas.data(), static_cast<uint32_t>(half_deltas.size()), false};
        GpuSkinDispatchItem sdr{right_asset, right_inst, 4u, &full_bone, nullptr, 1u, nullptr, 0u, false};
        CHECK(dev->RenderFrameAAA(fc, {sdl, sdr}, both_draws, {}, {}, nullptr));
        std::vector<float> vel_rg;
        int vw = 0, vh = 0;
        CHECK(dev->ReadbackVelocityBufferRG16F(vel_rg, vw, vh));
        auto ls = MeasureVelRegion131(vel_rg, vw, vh, 0, vw / 2);
        auto rs = MeasureVelRegion131(vel_rg, vw, vh, vw / 2, vw);
        CHECK(ls.nonzero_px > 200);
        CHECK(rs.nonzero_px > 200);
        CHECK(std::fabs(ls.mean_vy()) > 0.02f);
        CHECK(std::fabs(ls.mean_vy() - rs.mean_vy()) < 0.005f);
    }

    // Frame 2: Visibility gap for left panel (omit left from draws & dispatches)
    {
        GpuSkinDispatchItem sdr{right_asset, right_inst, 4u, &full_bone, nullptr, 1u, nullptr, 0u, false};
        CHECK(dev->RenderFrameAAA(fc, {sdr}, {both_draws[1]}, {}, {}, nullptr));
    }

    // Frame 3: Left panel reappears moved back to neutral -> MUST NOT emit velocity spike!
    {
        GpuSkinDispatchItem sdl{left_asset, left_inst, 4u, &ident, nullptr, 1u, nullptr, 0u, false};
        GpuSkinDispatchItem sdr{right_asset, right_inst, 4u, &full_bone, nullptr, 1u, nullptr, 0u, false};
        CHECK(dev->RenderFrameAAA(fc, {sdl, sdr}, both_draws, {}, {}, nullptr));
        std::vector<float> vel_rg;
        int vw = 0, vh = 0;
        CHECK(dev->ReadbackVelocityBufferRG16F(vel_rg, vw, vh));
        auto ls = MeasureVelRegion131(vel_rg, vw, vh, 0, vw / 2);
        CHECK(ls.max_mag < 0.002f);
    }

    // Frame 4: Asset replacement on left panel (left_asset -> alt_asset shifted +30cm) -> MUST NOT emit velocity spike!
    {
        GpuSkinDispatchItem sdl{alt_asset, left_inst, 4u, &ident, nullptr, 1u, nullptr, 0u, false};
        GpuSkinDispatchItem sdr{right_asset, right_inst, 4u, &full_bone, nullptr, 1u, nullptr, 0u, false};
        CHECK(dev->RenderFrameAAA(fc, {sdl, sdr}, both_draws, {}, {}, nullptr));
        std::vector<float> vel_rg;
        int vw = 0, vh = 0;
        CHECK(dev->ReadbackVelocityBufferRG16F(vel_rg, vw, vh));
        auto ls = MeasureVelRegion131(vel_rg, vw, vh, 0, vw / 2);
        CHECK(ls.max_mag < 0.002f);
    }

    dev->Shutdown();
}

OOO_TEST(Issue131_RendererEndToEnd_SetMorphTarget_Metal) {
    if (!ooo_test::HasLivePlatformGpu()) {
        if (ooo_test::RequireLiveGpu()) CHECK(false);
        return;
    }

    ScopedCvarInt131 cv_taa("r.VioTAA", 0);
    ScopedCvarInt131 cv_rt("r.RayTracing", 0);

    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 320;
    cfg.height = 180;
#if defined(__APPLE__)
    cfg.rhi_backend = RHIBackendPreference::Metal3;
#endif
    CHECK(srv.Initialize(cfg));
    CHECK(srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issue131","version":"1.0"}}})")
        .find("\"serverInfo\"") != std::string::npos);

    // Fix camera looking straight at +Y from (0, -320, 20)
    srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"camera_set_view","arguments":{"location":[0,-320,20],"look_at":[0,0,20],"fov":55}}})");

    UWorld* world = srv.World();
    Renderer* renderer = srv.GetRenderer();
    CHECK(world != nullptr && renderer != nullptr && renderer->Device() != nullptr);

    USkeletalMesh* left_mesh = BuildPanelSkeletalMesh131(world, -100.f, -20.f, -30.f, 40.f, 30.0f);
    USkeletalMesh* right_mesh = BuildPanelSkeletalMesh131(world, 20.f, 100.f, -30.f, 40.f, 30.0f);

    AActor* left_actor = world->SpawnActor<AActor>(FTransform::Identity);
    AActor* right_actor = world->SpawnActor<AActor>(FTransform::Identity);
    auto* left_skc = NewObject<USkeletalMeshComponent>(left_actor);
    auto* right_skc = NewObject<USkeletalMeshComponent>(right_actor);
    left_actor->SetRootComponent(left_skc);
    right_actor->SetRootComponent(right_skc);
    left_skc->SetSkinnedAsset(left_mesh);
    right_skc->SetSkinnedAsset(right_mesh);
    left_skc->RegisterComponent();
    right_skc->RegisterComponent();

    auto renderAndMeasure = [&](HalfVelStats131& out_l, HalfVelStats131& out_r) {
        FrameMetrics fm{};
        CHECK(renderer->RenderWorld(world, nullptr, nullptr, fm));
        std::vector<float> vel_rg;
        int vw = 0, vh = 0;
        CHECK(renderer->Device()->ReadbackVelocityBufferRG16F(vel_rg, vw, vh));
        CHECK(vw > 0 && vh > 0);
        out_l = MeasureVelRegion131(vel_rg, vw, vh, 0, vw / 2);
        out_r = MeasureVelRegion131(vel_rg, vw, vh, vw / 2, vw);
    };

    HalfVelStats131 l0{}, r0{}, l1{}, r1{}, l2{}, r2{}, l3{}, r3{};
    // Neutral
    renderAndMeasure(l0, r0);
    CHECK(l0.max_mag < 0.002f);
    CHECK(r0.max_mag < 0.002f);

    // Raised: left via SetMorphTarget, right via root bone transform
    left_skc->SetMorphTarget(FName(TEXT("Lift")), 1.0f);
    right_skc->BoneSpaceTransforms[0] = FTransform(FVector(0.0, 0.0, 30.0));
    right_skc->MarkRefreshTransformDirty();
    renderAndMeasure(l1, r1);
    CHECK(l1.nonzero_px > 200);
    CHECK(r1.nonzero_px > 200);
    CHECK(std::fabs(l1.mean_vy()) > 0.02f);
    CHECK((l1.mean_vy() * r1.mean_vy()) > 0.0f);
    CHECK(std::fabs(l1.mean_vy() - r1.mean_vy()) < 0.006f);

    // Held
    renderAndMeasure(l2, r2);
    CHECK(l2.max_mag < 0.002f);
    CHECK(r2.max_mag < 0.002f);

    // Return to neutral
    left_skc->SetMorphTarget(FName(TEXT("Lift")), 0.0f);
    right_skc->BoneSpaceTransforms[0] = FTransform::Identity;
    right_skc->MarkRefreshTransformDirty();
    renderAndMeasure(l3, r3);
    CHECK(l3.nonzero_px > 200);
    CHECK(r3.nonzero_px > 200);
    CHECK((l3.mean_vy() * l1.mean_vy()) < 0.0f);
    CHECK(std::fabs(l3.mean_vy() - r3.mean_vy()) < 0.006f);

    srv.Shutdown();
}

OOO_TEST(Issue131_DX12ParitySourceCheck) {
    std::ifstream f("src/rhi/dx12/rhi_dx12_win32.inl");
    CHECK(f.is_open());
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string src = ss.str();
    CHECK(src.find("CopyResource(rs.prev_out_vb, rs.out_vb)") != std::string::npos);
    CHECK(src.find("was_drawn_last_frame") != std::string::npos);
    CHECK(src.find("last_skinned_frame == frame_seq") != std::string::npos);
    CHECK(src.find("reset_motion_history") != std::string::npos);
}
