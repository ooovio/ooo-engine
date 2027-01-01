#include "test_framework.h"
#include "test_platform_helpers.h"

#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ue/Components/PoseableMeshComponent.h"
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

struct ScopedCvarInt132 {
    const char* name = nullptr;
    int prev = 0;
    bool had = false;
    ScopedCvarInt132(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
            prev = cv->GetInt();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarInt132() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

GpuMat4 MakeIdentityMat132() {
    GpuMat4 m{};
    m.m[0] = m.m[5] = m.m[10] = m.m[15] = 1.0f;
    return m;
}

GpuMat4 MulMat132(const GpuMat4& a, const GpuMat4& b) {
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

GpuMat4 MakeLookAtZUp132(const FVector& eye, const FVector& tgt) {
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

GpuMat4 MakePersp132(float fov_deg, float aspect, float zn, float zf) {
    const float f = 1.0f / std::tan(fov_deg * 0.5f * 3.1415926535f / 180.0f);
    GpuMat4 m{};
    m.m[0] = f / aspect;
    m.m[5] = f;
    m.m[10] = zf / (zn - zf);
    m.m[11] = -1.0f;
    m.m[14] = (zf * zn) / (zn - zf);
    return m;
}

GpuFrameConstants MakeStaticFrame132(int w, int h) {
    GpuFrameConstants fc{};
    const FVector eye(0.0, -320.0, 0.0);
    const FVector tgt(0.0, 0.0, 0.0);
    fc.view_proj = MulMat132(MakePersp132(55.0f, static_cast<float>(w) / static_cast<float>(h), 5.0f, 10000.0f),
                             MakeLookAtZUp132(eye, tgt));
    fc.prev_view_proj = fc.view_proj;
    fc.camera_pos[0] = static_cast<float>(eye.X);
    fc.camera_pos[1] = static_cast<float>(eye.Y);
    fc.camera_pos[2] = static_cast<float>(eye.Z);
    fc.sun_dir[0] = 0.25f; fc.sun_dir[1] = -0.8f; fc.sun_dir[2] = 0.55f; fc.sun_dir[3] = 2.5f;
    fc.sun_color[0] = fc.sun_color[1] = fc.sun_color[2] = fc.sun_color[3] = 1.0f;
    fc.sky_color[0] = 0.45f; fc.sky_color[1] = 0.65f; fc.sky_color[2] = 0.9f;
    fc.scene_tint[0] = fc.scene_tint[1] = fc.scene_tint[2] = fc.scene_tint[3] = 1.0f;
    return fc;
}

// Eight shared vertices arranged as two separated quads:
//   Lower quad (verts 0..3): x in [-60, 60], z in [-75, -20]
//   Upper quad (verts 4..7): x in [-60, 60], z in [ 20,  75]
void BuildTwoQuadSkinVertices132(uint32_t total_verts, std::vector<GpuSkinVertex>& out_v) {
    out_v.clear();
    out_v.reserve(total_verts);
    const float coords[8][2] = {
        {-60.f, -75.f}, {60.f, -75.f}, {60.f, -20.f}, {-60.f, -20.f},
        {-60.f,  20.f}, {60.f,  20.f}, {60.f,  75.f}, {-60.f,  75.f}
    };
    for (uint32_t i = 0; i < total_verts; ++i) {
        GpuSkinVertex sv{};
        if (i < 8u) {
            sv.pos[0] = coords[i][0];
            sv.pos[1] = 0.0f;
            sv.pos[2] = coords[i][1];
        } else {
            sv.pos[0] = 0.0f;
            sv.pos[1] = 0.0f;
            sv.pos[2] = 0.0f;
        }
        sv.source_vertex_id = i;
        sv.normal[1] = -32767;
        sv.color[0] = 240; sv.color[1] = 240; sv.color[2] = 240; sv.color[3] = 255;
        sv.bone_indices[0] = 0u;
        sv.bone_weights[0] = 255u;
        out_v.push_back(sv);
    }
}

USkeletalMesh* BuildTwoQuadSkeletalMesh132(UWorld* world, bool index_upper, uint32_t extra_unreferenced_verts = 0u) {
    auto* mesh = NewObject<USkeletalMesh>(world);
    FMeshBoneInfo root{};
    root.Name = FName(TEXT("Root"));
    root.ParentIndex = INDEX_NONE;
    mesh->RefSkeleton.RefBoneInfo.Add(root);
    mesh->RefSkeleton.RefBonePose.Add(FTransform::Identity);

    const float coords[8][2] = {
        {-60.f, -75.f}, {60.f, -75.f}, {60.f, -20.f}, {-60.f, -20.f},
        {-60.f,  20.f}, {60.f,  20.f}, {60.f,  75.f}, {-60.f,  75.f}
    };
    const uint32_t nv = 8u + extra_unreferenced_verts;
    for (uint32_t i = 0; i < nv; ++i) {
        const float px = (i < 8u) ? coords[i][0] : 0.0f;
        const float pz = (i < 8u) ? coords[i][1] : 0.0f;
        mesh->BasePositions.Add(FVector3f(px, 0.0f, pz));
        mesh->BaseNormals.Add(FVector3f(0.0f, -1.0f, 0.0f));
        mesh->BaseTangents.Add(FVector3f(1.0f, 0.0f, 0.0f));
        mesh->BaseUVs.Add(FVector2f(0.0f, 0.0f));
        mesh->BaseColors.Add(FColor(240, 240, 240, 255));
        mesh->SourceVertexIds.Add(i);
        FSkinVertexInfluence inf{};
        inf.BoneIndices[0] = 0;
        inf.BoneWeights[0] = 255;
        mesh->SkinInfluences.Add(inf);
    }
    const uint32 b = index_upper ? 4u : 0u;
    const uint32 idx[] = {b + 0, b + 1, b + 2, b + 0, b + 2, b + 3,
                          b + 0, b + 2, b + 1, b + 0, b + 3, b + 2};
    for (uint32 v : idx) mesh->Indices.Add(v);
    mesh->Bounds = FBox(FVector(-65.0, -10.0, -80.0), FVector(65.0, 10.0, 80.0));
    return mesh;
}

struct QuadPickCounts132 {
    int upper_px = 0; // Top half of image (smaller y -> higher +Z)
    int lower_px = 0; // Bottom half of image (larger y -> lower -Z)
};

QuadPickCounts132 CountUpperLowerPickPixels132(const std::vector<uint32_t>& picks, int w, int h, uint32_t want_id) {
    QuadPickCounts132 out{};
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const uint32_t pid = picks[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)];
            const bool match = (want_id == 0u) ? (pid != 0u) : (pid == want_id);
            if (!match) continue;
            if (y < h / 2) out.upper_px++;
            else out.lower_px++;
        }
    }
    return out;
}

} // namespace

OOO_TEST(Issue132_PoseableAssetSwap_EqualVertexCount_Renderer_Metal) {
    if (!ooo_test::HasLivePlatformGpu()) {
        if (ooo_test::RequireLiveGpu()) CHECK(false);
        return;
    }

    ScopedCvarInt132 cv_taa("r.VioTAA", 0);
    ScopedCvarInt132 cv_rt("r.RayTracing", 0);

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
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issue132","version":"1.0"}}})")
        .find("\"serverInfo\"") != std::string::npos);
    srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"camera_set_view","arguments":{"location":[0,-320,0],"look_at":[0,0,0],"fov":55}}})");

    UWorld* world = srv.World();
    Renderer* renderer = srv.GetRenderer();
    CHECK(world != nullptr && renderer != nullptr && renderer->Device() != nullptr);

    // Assets A & B: identical root, positions, bounds, material, and 8 vertices; A indexes lower 4, B indexes upper 4.
    USkeletalMesh* asset_a = BuildTwoQuadSkeletalMesh132(world, false, 0u);
    USkeletalMesh* asset_b = BuildTwoQuadSkeletalMesh132(world, true, 0u);
    USkeletalMesh* asset_c_9v = BuildTwoQuadSkeletalMesh132(world, true, 1u); // positive control with 9th vertex

    AActor* actor = world->SpawnActor<AActor>(FTransform::Identity);
    auto* pose = NewObject<UPoseableMeshComponent>(actor);
    actor->SetRootComponent(pose);
    pose->RegisterComponent();

    auto renderPick = [&]() -> QuadPickCounts132 {
        FrameMetrics fm{};
        CHECK(renderer->RenderWorld(world, nullptr, nullptr, fm));
        std::vector<uint32_t> picks;
        int pw = 0, ph = 0;
        CHECK(renderer->Device()->ReadbackActorPickIds(picks, pw, ph));
        CHECK(pw > 0 && ph > 0);
        return CountUpperLowerPickPixels132(picks, pw, ph, 0u);
    };

    // 1. Bind A -> draw -> lower quad visible, upper empty
    pose->SetSkinnedAsset(asset_a);
    pose->RefreshBoneTransforms();
    const QuadPickCounts132 c_a1 = renderPick();
    CHECK(c_a1.lower_px > 500);
    CHECK(c_a1.upper_px == 0);

    // 2. Swap to B (equal vertex count 8!) -> upper quad visible, lower empty, zero velocity spike
    pose->SetSkinnedAsset(asset_b);
    pose->RefreshBoneTransforms();
    const QuadPickCounts132 c_b1 = renderPick();
    CHECK(c_b1.upper_px > 500);
    CHECK(c_b1.lower_px == 0);
    {
        std::vector<float> vel_rg;
        int vw = 0, vh = 0;
        CHECK(renderer->Device()->ReadbackVelocityBufferRG16F(vel_rg, vw, vh));
        float max_v = 0.0f;
        for (size_t i = 0; i + 1 < vel_rg.size(); i += 2) {
            max_v = std::max(max_v, std::hypot(vel_rg[i], vel_rg[i + 1]));
        }
        CHECK(max_v < 0.002f);
    }

    // 3. Swap back B -> A at equal capacity -> lower quad visible, upper empty, ZERO GPU allocation growth!
    const uint64_t gpu_before_b_to_a = renderer->Device()->AllocatedGpuBytes();
    pose->SetSkinnedAsset(asset_a);
    pose->RefreshBoneTransforms();
    const QuadPickCounts132 c_a2 = renderPick();
    const uint64_t gpu_after_b_to_a = renderer->Device()->AllocatedGpuBytes();
    CHECK(c_a2.lower_px > 500);
    CHECK(c_a2.upper_px == 0);
    CHECK(gpu_after_b_to_a <= gpu_before_b_to_a);

    // 4. Positive control: swap to 9-vertex asset C -> upper quad visible, lower empty
    pose->SetSkinnedAsset(asset_c_9v);
    pose->RefreshBoneTransforms();
    const QuadPickCounts132 c_c = renderPick();
    CHECK(c_c.upper_px > 500);
    CHECK(c_c.lower_px == 0);

    // 5. Compare against a fresh B component (must match c_b1 exact pixel counts!)
    pose->SetVisibility(false);
    AActor* fresh_actor = world->SpawnActor<AActor>(FTransform::Identity);
    auto* fresh_pose = NewObject<UPoseableMeshComponent>(fresh_actor);
    fresh_actor->SetRootComponent(fresh_pose);
    fresh_pose->SetSkinnedAsset(asset_b);
    fresh_pose->RefreshBoneTransforms();
    fresh_pose->RegisterComponent();
    const QuadPickCounts132 c_fresh_b = renderPick();
    CHECK(c_fresh_b.upper_px == c_b1.upper_px);
    CHECK(c_fresh_b.lower_px == 0);

    srv.Shutdown();
}

OOO_TEST(Issue132_DifferentIndexCounts_Widths_AllocationFree_Metal) {
    if (!ooo_test::HasLivePlatformGpu()) {
        if (ooo_test::RequireLiveGpu()) CHECK(false);
        return;
    }

    auto dev = ooo_test::CreatePlatformTestRHIDevice();
    CHECK(dev != nullptr);
    const int W = 320, H = 180;
    CHECK(dev->Initialize(W, H, true, nullptr));

    std::vector<GpuSkinVertex> v8, v65536;
    BuildTwoQuadSkinVertices132(8u, v8);
    BuildTwoQuadSkinVertices132(65536u, v65536);

    const std::vector<uint32_t> idx_lower6  = {0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2};
    const std::vector<uint32_t> idx_upper6  = {4, 5, 6, 4, 6, 7, 4, 6, 5, 4, 7, 6};
    const std::vector<uint32_t> idx_both12  = {0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2,
                                               4, 5, 6, 4, 6, 7, 4, 6, 5, 4, 7, 6};

    const Uuid7 asset_lower = Uuid7::New();
    const Uuid7 asset_upper = Uuid7::New();
    const Uuid7 asset_both  = Uuid7::New();
    const Uuid7 asset_u32   = Uuid7::New();
    const Uuid7 inst_id     = Uuid7::New();

    CHECK(dev->UploadSkinnedAsset(asset_lower, v8.data(), 8u, idx_lower6.data(), static_cast<uint32_t>(idx_lower6.size())));
    CHECK(dev->UploadSkinnedAsset(asset_upper, v8.data(), 8u, idx_upper6.data(), static_cast<uint32_t>(idx_upper6.size())));
    CHECK(dev->UploadSkinnedAsset(asset_both,  v8.data(), 8u, idx_both12.data(), static_cast<uint32_t>(idx_both12.size())));
    CHECK(dev->UploadSkinnedAsset(asset_u32,   v65536.data(), 65536u, idx_upper6.data(), static_cast<uint32_t>(idx_upper6.size())));

    const GpuFrameConstants fc = MakeStaticFrame132(W, H);
    const GpuMat4 ident = MakeIdentityMat132();

    auto drawAsset = [&](const Uuid7& aid, uint32_t vcnt, uint32_t icnt) -> QuadPickCounts132 {
        GpuSkinDispatchItem sd{};
        sd.asset_id = aid;
        sd.instance_mesh_id = inst_id;
        sd.vertex_count = vcnt;
        sd.bone_matrices = &ident;
        sd.bone_count = 1u;

        RenderDrawItem di{};
        di.mesh_id = inst_id;
        di.vertex_count = vcnt;
        di.index_count = icnt;
        di.uniforms.model = ident;
        di.has_skinned_prev_pos = true;
        di.uniforms.base_color[0] = 0.9f; di.uniforms.base_color[1] = 0.9f;
        di.uniforms.base_color[2] = 0.9f; di.uniforms.base_color[3] = 1.0f;
        di.uniforms.material_params[0] = 0.5f;
        di.uniforms.material_flags[3] = 1.0f;
        di.actor_pick_id = 99u;

        CHECK(dev->RenderFrameAAA(fc, {sd}, {di}, {}, {}, nullptr));
        std::vector<uint32_t> picks;
        int pw = 0, ph = 0;
        CHECK(dev->ReadbackActorPickIds(picks, pw, ph));
        return CountUpperLowerPickPixels132(picks, pw, ph, 99u);
    };

    // 1. Equal vertex count (8), different contents (lower -> upper -> both -> lower) with ZERO alloc growth!
    const QuadPickCounts132 p_low1 = drawAsset(asset_lower, 8u, static_cast<uint32_t>(idx_lower6.size()));
    CHECK(p_low1.lower_px > 500 && p_low1.upper_px == 0);

    const uint64_t bytes_steady = dev->AllocatedGpuBytes();
    const QuadPickCounts132 p_low_repeat = drawAsset(asset_lower, 8u, static_cast<uint32_t>(idx_lower6.size()));
    CHECK(p_low_repeat.lower_px == p_low1.lower_px && p_low_repeat.upper_px == 0);
    CHECK_EQ(dev->AllocatedGpuBytes(), bytes_steady); // Unchanged topology stays strictly allocation-free!

    const QuadPickCounts132 p_up1 = drawAsset(asset_upper, 8u, static_cast<uint32_t>(idx_upper6.size()));
    CHECK(p_up1.upper_px > 500 && p_up1.lower_px == 0);
    CHECK_EQ(dev->AllocatedGpuBytes(), bytes_steady); // Equal-capacity swap stays strictly allocation-free!

    // Different index count (24 vs 12) at equal vertex count (8)
    const QuadPickCounts132 p_both = drawAsset(asset_both, 8u, static_cast<uint32_t>(idx_both12.size()));
    CHECK(p_both.lower_px > 500 && p_both.upper_px > 500);
    CHECK_EQ(dev->AllocatedGpuBytes(), bytes_steady);

    // 2. Different index width: 16-bit (8 verts) -> 32-bit (65536 verts) -> 16-bit (8 verts)
    const QuadPickCounts132 p_u32 = drawAsset(asset_u32, 65536u, static_cast<uint32_t>(idx_upper6.size()));
    CHECK(p_u32.upper_px > 500 && p_u32.lower_px == 0);

    const QuadPickCounts132 p_back16 = drawAsset(asset_lower, 8u, static_cast<uint32_t>(idx_lower6.size()));
    CHECK(p_back16.lower_px > 500 && p_back16.upper_px == 0);

    dev->Shutdown();
}

OOO_TEST(Issue132_DX12CacheParitySourceCheck) {
    std::ifstream f("src/rhi/dx12/rhi_dx12_win32.inl");
    CHECK(f.is_open());
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string src = ss.str();
    CHECK(src.find("inst.bound_asset_id != sd.asset_id") != std::string::npos);
    CHECK(src.find("inst.bound_asset_revision != sa.upload_revision") != std::string::npos);
    CHECK(src.find("inst.index_format = sa.index_format;") != std::string::npos);
    CHECK(src.find("inst.index_stride = sa.index_stride;") != std::string::npos);
    CHECK(src.find("rt_blas_cache_.erase(sd.instance_mesh_id);") != std::string::npos);
    CHECK(src.find("DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT") != std::string::npos);
}
