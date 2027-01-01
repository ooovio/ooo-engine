#include "test_framework.h"
#include "test_platform_helpers.h"

#include "ooo/mcp_server.h"
#include "ooo/renderer.h"
#include "ooo/rhi.h"
#include "ooo/vio_vsm.h"
#include "ue/Camera/CameraActor.h"
#include "ue/Components/InstancedStaticMeshComponent.h"
#include "ue/Components/SkeletalMeshComponent.h"
#include "ue/Engine/World.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace ooo;

namespace {

struct ScopedCvarInt133 {
    const char* name = nullptr;
    int prev = 0;
    bool had = false;
    ScopedCvarInt133(const char* n, int val) : name(n) {
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
            prev = cv->GetInt();
            had = true;
            cv->Set(val, ECVF_SetByCode);
        }
    }
    ~ScopedCvarInt133() {
        if (had) {
            if (auto* cv = IConsoleManager::Get().FindConsoleVariable(name)) {
                cv->Set(prev, ECVF_SetByCode);
            }
        }
    }
};

bool InitMcp133(McpServer& srv) {
    const std::string resp = srv.HandleJsonRpcMessage(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"issue133","version":"1.0"}}})");
    return resp.find("\"serverInfo\"") != std::string::npos;
}

void ClearDefaultSceneLightsAndGeometry133(UWorld* world) {
    if (!world) return;
    std::vector<AActor*> to_destroy;
    for (AActor* a : world->Actors) {
        if (!IsValid(a)) continue;
        if (Cast<ACameraActor>(a) || Cast<APlayerController>(a)) continue;
        to_destroy.push_back(a);
    }
    for (AActor* a : to_destroy) {
        a->Destroy();
    }
    world->Tick(0.0f);
}

TSharedPtr<FJsonObject> CallMcp133(McpServer& srv, int id, const std::string& tool, const std::string& args_json) {
    const std::string req =
        "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) +
        ",\"method\":\"tools/call\",\"params\":{\"name\":\"" + tool +
        "\",\"arguments\":" + args_json + "}}";
    const std::string resp = srv.HandleJsonRpcMessage(req);
    TSharedPtr<FJsonObject> root;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(resp.c_str())), root) || !root) return nullptr;
    const TSharedPtr<FJsonObject>* result = nullptr;
    if (!root->TryGetObjectField(TEXT("result"), result) || !result || !*result) return nullptr;
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!(*result)->TryGetArrayField(TEXT("content"), content) || !content || content->Num() == 0) return nullptr;
    FString txt;
    if (!(*content)[0] || (*content)[0]->Type != EJson::Object ||
        !(*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) return nullptr;
    TSharedPtr<FJsonObject> payload;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(txt), payload)) return nullptr;
    return payload;
}

// Measure mean luma in a small normalized screen patch centered at (u, v)
double SamplePatchLuma133(const std::vector<uint8_t>& rgba, int w, int h, float u, float v, int half_px = 5) {
    const int cx = std::clamp(static_cast<int>(u * static_cast<float>(w)), 0, w - 1);
    const int cy = std::clamp(static_cast<int>(v * static_cast<float>(h)), 0, h - 1);
    double sum = 0.0;
    int cnt = 0;
    for (int y = std::max(0, cy - half_px); y <= std::min(h - 1, cy + half_px); ++y) {
        for (int x = std::max(0, cx - half_px); x <= std::min(w - 1, cx + half_px); ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            const double lum = 0.2126 * rgba[idx + 0u] + 0.7152 * rgba[idx + 1u] + 0.0722 * rgba[idx + 2u];
            sum += lum;
            ++cnt;
        }
    }
    return cnt > 0 ? (sum / static_cast<double>(cnt)) : 0.0;
}

// Find maximum shadow darkening (ref_luma - cur_luma) of a 7x7 patch within [u0..u1, v0..v1]
double MaxShadowDropInRect133(const std::vector<uint8_t>& ref_rgba,
                              const std::vector<uint8_t>& cur_rgba,
                              int w, int h,
                              float u0, float u1, float v0, float v1,
                              float* out_best_u = nullptr, float* out_best_v = nullptr,
                              double* out_ref_lum = nullptr, double* out_cur_lum = nullptr) {
    const int x0 = std::clamp(static_cast<int>(u0 * static_cast<float>(w)), 4, w - 5);
    const int x1 = std::clamp(static_cast<int>(u1 * static_cast<float>(w)), 4, w - 5);
    const int y0 = std::clamp(static_cast<int>(v0 * static_cast<float>(h)), 4, h - 5);
    const int y1 = std::clamp(static_cast<int>(v1 * static_cast<float>(h)), 4, h - 5);
    double best_drop = -1e9;
    double best_ref = 0.0, best_cur = 0.0;
    int bx = x0, by = y0;
    for (int y = y0; y <= y1; y += 2) {
        for (int x = x0; x <= x1; x += 2) {
            double sr = 0.0, sc = 0.0;
            int c = 0;
            for (int dy = -3; dy <= 3; ++dy) {
                for (int dx = -3; dx <= 3; ++dx) {
                    const size_t idx = (static_cast<size_t>(y + dy) * static_cast<size_t>(w) + static_cast<size_t>(x + dx)) * 4u;
                    sr += 0.2126 * ref_rgba[idx + 0u] + 0.7152 * ref_rgba[idx + 1u] + 0.0722 * ref_rgba[idx + 2u];
                    sc += 0.2126 * cur_rgba[idx + 0u] + 0.7152 * cur_rgba[idx + 1u] + 0.0722 * cur_rgba[idx + 2u];
                    ++c;
                }
            }
            const double avg_r = sr / static_cast<double>(c);
            const double avg_c = sc / static_cast<double>(c);
            const double drop = avg_r - avg_c;
            if (drop > best_drop) {
                best_drop = drop;
                best_ref = avg_r;
                best_cur = avg_c;
                bx = x;
                by = y;
            }
        }
    }
    if (out_best_u) *out_best_u = static_cast<float>(bx) / static_cast<float>(w);
    if (out_best_v) *out_best_v = static_cast<float>(by) / static_cast<float>(h);
    if (out_ref_lum) *out_ref_lum = best_ref;
    if (out_cur_lum) *out_cur_lum = best_cur;
    return best_drop;
}

void RunMcpMoveAndDestroyScenario133(bool start_at_b, bool use_vsm) {
    ScopedCvarInt133 cv_rt("r.RayTracing", 0);
    ScopedCvarInt133 cv_taa("r.VioTAA", 0);
    ScopedCvarInt133 cv_gtao("r.GTAO", 0);
    ScopedCvarInt133 cv_gi("r.VioGI", 0);
    ScopedCvarInt133 cv_ae("r.AutoExposure", 0);
    ScopedCvarInt133 cv_sh("r.Shadow.Enable", 1);
    ScopedCvarInt133 cv_vsm("r.Shadow.Virtual", use_vsm ? 1 : 0);

    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 320;
    cfg.height = 180;
#if defined(__APPLE__)
    cfg.rhi_backend = RHIBackendPreference::Metal3;
#endif
    CHECK(srv.Initialize(cfg));
    CHECK(InitMcp133(srv));
    ClearDefaultSceneLightsAndGeometry133(srv.World());

    // Fixed symmetric elevated camera at (0, -420, 260) looking at (0, 0, 0).
    // Sun shines along -Y/-Z (pitch=-60, yaw=-90), casting crisp symmetric shadows from raised cubes at y=+60, z=120
    // forward onto the unobstructed floor around y=-9, z=0 (left x=-100 -> u<0.5, right x=+100 -> u>0.5).
    CHECK(CallMcp133(srv, 2, "camera_set_view",
                     R"({"location":[0,-420,260],"look_at":[0,0,0],"fov":55})").IsValid());

    // Opaque light-gray floor plane
    CHECK(CallMcp133(srv, 3, "actor_spawn",
                     R"({"kind":"static_mesh","shape":"cube","size_cm":100,"location":[0,0,-10],"scale":[12,12,0.2],"color":[0.82,0.82,0.82,1],"roughness":0.85,"metallic":0.0})").IsValid());

    // Fixed directional light shining forward-downward (-Y, -Z) so A and B shadows are perfectly left/right symmetric
    CHECK(CallMcp133(srv, 4, "actor_spawn",
                     R"({"kind":"directional_light","location":[0,0,400],"rotation":[-60,-90,0],"color":[1,1,1],"intensity":4.0})").IsValid());

    auto renderFrames = [&](int n, std::vector<uint8_t>& rgba, int& w, int& h) {
        FrameMetrics fm{};
        for (int i = 0; i < n; ++i) {
            CHECK(srv.GetRenderer()->RenderWorld(srv.World(), nullptr, nullptr, fm));
        }
        CHECK(srv.GetRenderer()->ReadbackRGBA8(rgba, w, h));
        CHECK(w == 320 && h == 180);
    };

    // 0. Capture empty-floor shadow-off reference
    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.Shadow.Enable"))) {
        cv->Set(0, ECVF_SetByCode);
    }
    std::vector<uint8_t> ref_rgba;
    int rw = 0, rh = 0;
    renderFrames(3, ref_rgba, rw, rh);
    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.Shadow.Enable"))) {
        cv->Set(1, ECVF_SetByCode);
    }

    // Raised opaque cube at symmetric positions A (x=-100) and B (x=+100)
    const char* loc_a_json = R"([-100,60,120])";
    const char* loc_b_json = R"([100,60,120])";
    const char* start_loc = start_at_b ? loc_b_json : loc_a_json;
    const char* moved_loc = start_at_b ? loc_a_json : loc_b_json;

    auto spawn_res = CallMcp133(srv, 5, "actor_spawn",
        std::string(R"({"kind":"static_mesh","shape":"cube","size_cm":90,"location":)") + start_loc +
        R"(,"color":[0.2,0.35,0.75,1],"roughness":0.6,"metallic":0.0})");
    CHECK(spawn_res.IsValid());
    const std::string cube_id = spawn_res ? spawn_res->GetStringField(TEXT("actor_id")).Std() : "";
    CHECK(!cube_id.empty());

    // 1. Warm VSM page cache & locate shadow footprint at start position
    srv.World()->Tick(1.0f / 60.0f);
    std::vector<uint8_t> rgba_start;
    int w = 0, h = 0;
    renderFrames(8, rgba_start, w, h);

    // Measure floor regions (lower half of screen v in [0.45, 0.90]):
    // Note: MakeLookAtMatrixZUp uses left-handed right = cross(up, fwd) = (-1, 0, 0),
    // so -X (pos A = -100) projects to right half [0.50, 0.90] and +X (pos B = +100) to left half [0.10, 0.50].
    const float start_u0 = start_at_b ? 0.10f : 0.50f;
    const float start_u1 = start_at_b ? 0.50f : 0.90f;
    const float other_u0 = start_at_b ? 0.50f : 0.10f;
    const float other_u1 = start_at_b ? 0.90f : 0.50f;

    float sh_start_u = 0.f, sh_start_v = 0.f;
    double ref_at_start_lum = 0.0, start_shadow_lum = 0.0;
    const double start_drop = MaxShadowDropInRect133(ref_rgba, rgba_start, w, h, start_u0, start_u1, 0.45f, 0.90f,
                                                     &sh_start_u, &sh_start_v, &ref_at_start_lum, &start_shadow_lum);
    std::printf("  [Issue133 vsm=%d startB=%d] start shadow drop=%.1f (ref=%.1f cur=%.1f at %.2f,%.2f)\n",
                use_vsm ? 1 : 0, start_at_b ? 1 : 0, start_drop, ref_at_start_lum, start_shadow_lum, sh_start_u, sh_start_v);
    CHECK(start_drop > 25.0); // Clear shadow at starting position!

    // 2. Move cube via MCP actor_set_transform without moving camera
    auto move_res = CallMcp133(srv, 6, "actor_set_transform",
        std::string(R"({"actor_id":")") + cube_id + R"(","location":)" + moved_loc + "}");
    CHECK(move_res.IsValid());
    srv.World()->Tick(1.0f / 60.0f);
    std::vector<uint8_t> rgba_moved;
    renderFrames(8, rgba_moved, w, h);

    // Old shadow footprint MUST be cleared (matches lit shadow-off reference)!
    const double old_pos_after_move_lum = SamplePatchLuma133(rgba_moved, w, h, sh_start_u, sh_start_v, 3);
    CHECK(std::fabs(old_pos_after_move_lum - ref_at_start_lum) < 12.0);

    // New shadow footprint MUST be darkened!
    float sh_moved_u = 0.f, sh_moved_v = 0.f;
    double ref_at_moved_lum = 0.0, moved_shadow_lum = 0.0;
    const double moved_drop = MaxShadowDropInRect133(ref_rgba, rgba_moved, w, h, other_u0, other_u1, 0.45f, 0.90f,
                                                     &sh_moved_u, &sh_moved_v, &ref_at_moved_lum, &moved_shadow_lum);
    std::printf("  [Issue133 vsm=%d startB=%d] moved shadow drop=%.1f (ref=%.1f cur=%.1f at %.2f,%.2f) old_diff=%.1f\n",
                use_vsm ? 1 : 0, start_at_b ? 1 : 0, moved_drop, ref_at_moved_lum, moved_shadow_lum,
                sh_moved_u, sh_moved_v, std::fabs(old_pos_after_move_lum - ref_at_start_lum));
    CHECK(moved_drop > 25.0);

    // 3. Destroy cube via MCP actor_destroy -> tick + render to steady state
    auto del_res = CallMcp133(srv, 7, "actor_destroy",
        std::string(R"({"actor_id":")") + cube_id + R"("})");
    CHECK(del_res.IsValid());
    srv.World()->Tick(1.0f / 60.0f);
    std::vector<uint8_t> rgba_destroyed;
    renderFrames(8, rgba_destroyed, w, h);

    // Verify cube actor no longer exists in world
    Uuid7 parsed_id{};
    CHECK(Uuid7::FromString(cube_id, parsed_id));
    bool found_cube = false;
    for (AActor* a : srv.World()->Actors) {
        if (IsValid(a) && a->ObjectId == parsed_id) found_cube = true;
    }
    CHECK(!found_cube);

    // Verify BOTH old and moved shadow footprints match the empty-floor shadow-off reference (ZERO ghost silhouette!)
    const double after_del_start_lum = SamplePatchLuma133(rgba_destroyed, w, h, sh_start_u, sh_start_v, 3);
    const double after_del_moved_lum = SamplePatchLuma133(rgba_destroyed, w, h, sh_moved_u, sh_moved_v, 3);
    CHECK(std::fabs(after_del_start_lum - ref_at_start_lum) < 15.0);
    CHECK(std::fabs(after_del_moved_lum - ref_at_moved_lum) < 15.0);

    srv.Shutdown();
}

USkeletalMesh* BuildMorphCasterMesh133(UWorld* world, float shift_x_cm) {
    auto* mesh = NewObject<USkeletalMesh>(world);
    FMeshBoneInfo root{};
    root.Name = FName(TEXT("Root"));
    root.ParentIndex = INDEX_NONE;
    mesh->RefSkeleton.RefBoneInfo.Add(root);
    mesh->RefSkeleton.RefBonePose.Add(FTransform::Identity);

    // Horizontal opaque blocker slab at Z=120, X in [-145, -55], Y in [15, 105]
    const float xs[4] = {-145.f, -55.f, -55.f, -145.f};
    const float ys[4] = {15.f, 15.f, 105.f, 105.f};
    for (uint32 i = 0; i < 4; ++i) {
        mesh->BasePositions.Add(FVector3f(xs[i], ys[i], 120.f));
        mesh->BaseNormals.Add(FVector3f(0.f, 0.f, 1.f));
        mesh->BaseTangents.Add(FVector3f(1.f, 0.f, 0.f));
        mesh->BaseUVs.Add(FVector2f(0.f, 0.f));
        mesh->BaseColors.Add(FColor(80, 120, 210, 255));
        mesh->SourceVertexIds.Add(i);
        FSkinVertexInfluence inf{};
        inf.BoneIndices[0] = 0;
        inf.BoneWeights[0] = 255;
        mesh->SkinInfluences.Add(inf);
    }
    const uint32 idx[] = {0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2};
    for (uint32 v : idx) mesh->Indices.Add(v);
    mesh->Bounds = FBox(FVector(-150.0, 10.0, 110.0), FVector(-50.0 + shift_x_cm, 110.0, 130.0));

    auto* mt = NewObject<UMorphTarget>(mesh, FName(TEXT("ShiftX")));
    FMorphTargetLODModel lod{};
    lod.NumBaseMeshVerts = 4;
    for (uint32 i = 0; i < 4; ++i) {
        FMorphTargetDelta d{};
        d.PositionDelta = FVector3f(shift_x_cm, 0.f, 0.f);
        d.TangentZDelta = FVector3f(0.f, 0.f, 0.f);
        d.SourceIdx = i;
        lod.Vertices.Add(d);
    }
    mt->MorphLODModels.Add(lod);
    mesh->MorphTargets.Add(mt);
    return mesh;
}

void RunMorphDeformShadowScenario133(bool use_vsm) {
    ScopedCvarInt133 cv_rt("r.RayTracing", 0);
    ScopedCvarInt133 cv_taa("r.VioTAA", 0);
    ScopedCvarInt133 cv_gtao("r.GTAO", 0);
    ScopedCvarInt133 cv_gi("r.VioGI", 0);
    ScopedCvarInt133 cv_ae("r.AutoExposure", 0);
    ScopedCvarInt133 cv_sh("r.Shadow.Enable", 1);
    ScopedCvarInt133 cv_vsm("r.Shadow.Virtual", use_vsm ? 1 : 0);

    McpServer srv;
    McpServerConfig cfg{};
    cfg.headless = true;
    cfg.width = 320;
    cfg.height = 180;
#if defined(__APPLE__)
    cfg.rhi_backend = RHIBackendPreference::Metal3;
#endif
    CHECK(srv.Initialize(cfg));
    CHECK(InitMcp133(srv));
    ClearDefaultSceneLightsAndGeometry133(srv.World());
    CHECK(CallMcp133(srv, 2, "camera_set_view",
                     R"({"location":[0,-420,260],"look_at":[0,0,0],"fov":55})").IsValid());
    CHECK(CallMcp133(srv, 3, "actor_spawn",
                     R"({"kind":"static_mesh","shape":"cube","size_cm":100,"location":[0,0,-10],"scale":[12,12,0.2],"color":[0.82,0.82,0.82,1],"roughness":0.85,"metallic":0.0})").IsValid());
    CHECK(CallMcp133(srv, 4, "actor_spawn",
                     R"({"kind":"directional_light","location":[0,0,400],"rotation":[-60,-90,0],"color":[1,1,1],"intensity":4.0})").IsValid());

    auto renderFrames = [&](int n, std::vector<uint8_t>& rgba, int& w, int& h) {
        FrameMetrics fm{};
        for (int i = 0; i < n; ++i) {
            CHECK(srv.GetRenderer()->RenderWorld(srv.World(), nullptr, nullptr, fm));
        }
        CHECK(srv.GetRenderer()->ReadbackRGBA8(rgba, w, h));
    };

    // Capture shadow-off reference
    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.Shadow.Enable"))) cv->Set(0, ECVF_SetByCode);
    std::vector<uint8_t> ref_rgba;
    int w = 0, h = 0;
    renderFrames(3, ref_rgba, w, h);
    if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.Shadow.Enable"))) cv->Set(1, ECVF_SetByCode);

    // Spawn stationary skinned component (transform NEVER changes — ONLY morph target shifts vertices +200cm X!)
    USkeletalMesh* skm = BuildMorphCasterMesh133(srv.World(), 200.0f);
    AActor* act = srv.World()->SpawnActor<AActor>(FTransform::Identity);
    auto* skc = NewObject<USkeletalMeshComponent>(act);
    act->SetRootComponent(skc);
    skc->SetSkinnedAsset(skm);
    skc->RegisterComponent();

    // Neutral pose (-X -> right half [0.50, 0.90]) -> shadow at A
    std::vector<uint8_t> rgba_a;
    renderFrames(8, rgba_a, w, h);
    float ua = 0.f, va = 0.f;
    double ref_a = 0.0, lum_a = 0.0;
    const double drop_a = MaxShadowDropInRect133(ref_rgba, rgba_a, w, h, 0.50f, 0.90f, 0.45f, 0.90f, &ua, &va, &ref_a, &lum_a);
    CHECK(drop_a > 25.0);

    // Morph to +200cm X (+X -> left half [0.10, 0.50]) with component transform COMPLETELY UNCHANGED!
    skc->SetMorphTarget(FName(TEXT("ShiftX")), 1.0f);
    std::vector<uint8_t> rgba_b;
    renderFrames(8, rgba_b, w, h);

    // Old shadow at A MUST be cleared; new shadow at B MUST appear (tests both VSM AND conventional CSM cache!)
    const double old_a_after_morph = SamplePatchLuma133(rgba_b, w, h, ua, va, 3);
    CHECK(std::fabs(old_a_after_morph - ref_a) < 12.0);
    float ub = 0.f, vb = 0.f;
    double ref_b = 0.0, lum_b = 0.0;
    const double drop_b = MaxShadowDropInRect133(ref_rgba, rgba_b, w, h, 0.10f, 0.50f, 0.45f, 0.90f, &ub, &vb, &ref_b, &lum_b);
    CHECK(drop_b > 25.0);

    srv.Shutdown();
}

} // namespace

OOO_TEST(Issue133_McpMoveAndDestroy_VsmAndCsm_Metal) {
    if (!ooo_test::HasLivePlatformGpu()) {
        if (ooo_test::RequireLiveGpu()) CHECK(false);
        return;
    }
    // 1. VSM: A -> B -> destroy
    RunMcpMoveAndDestroyScenario133(/*start_at_b=*/false, /*use_vsm=*/true);
    // 2. VSM: B -> A -> destroy (mirrored fresh world)
    RunMcpMoveAndDestroyScenario133(/*start_at_b=*/true, /*use_vsm=*/true);
    // 3. Conventional CSM control (r.Shadow.Virtual=0)
    RunMcpMoveAndDestroyScenario133(/*start_at_b=*/false, /*use_vsm=*/false);
}

OOO_TEST(Issue133_StationaryMorphDeformation_VsmAndCsm_Metal) {
    if (!ooo_test::HasLivePlatformGpu()) {
        if (ooo_test::RequireLiveGpu()) CHECK(false);
        return;
    }
    // Stationary component morph deformation MUST invalidate BOTH VSM and conventional CSM cache!
    RunMorphDeformShadowScenario133(/*use_vsm=*/true);
    RunMorphDeformShadowScenario133(/*use_vsm=*/false);
}

OOO_TEST(Issue133_InstancedMotion_VsmAndCsm_Metal) {
    if (!ooo_test::HasLivePlatformGpu()) {
        if (ooo_test::RequireLiveGpu()) CHECK(false);
        return;
    }
    for (int mode = 0; mode < 2; ++mode) {
        const bool use_vsm = (mode == 0);
        ScopedCvarInt133 cv_rt("r.RayTracing", 0);
        ScopedCvarInt133 cv_taa("r.VioTAA", 0);
        ScopedCvarInt133 cv_gtao("r.GTAO", 0);
        ScopedCvarInt133 cv_gi("r.VioGI", 0);
        ScopedCvarInt133 cv_ae("r.AutoExposure", 0);
        ScopedCvarInt133 cv_sh("r.Shadow.Enable", 1);
        ScopedCvarInt133 cv_vsm("r.Shadow.Virtual", use_vsm ? 1 : 0);

        McpServer srv;
        McpServerConfig cfg{};
        cfg.headless = true;
        cfg.width = 320;
        cfg.height = 180;
#if defined(__APPLE__)
        cfg.rhi_backend = RHIBackendPreference::Metal3;
#endif
        CHECK(srv.Initialize(cfg));
        CHECK(InitMcp133(srv));
        ClearDefaultSceneLightsAndGeometry133(srv.World());
        CHECK(CallMcp133(srv, 2, "camera_set_view",
                         R"({"location":[0,-420,260],"look_at":[0,0,0],"fov":55})").IsValid());
        CHECK(CallMcp133(srv, 3, "actor_spawn",
                         R"({"kind":"static_mesh","shape":"cube","size_cm":100,"location":[0,0,-10],"scale":[12,12,0.2],"color":[0.82,0.82,0.82,1],"roughness":0.85,"metallic":0.0})").IsValid());
        CHECK(CallMcp133(srv, 4, "actor_spawn",
                         R"({"kind":"directional_light","location":[0,0,400],"rotation":[-60,-90,0],"color":[1,1,1],"intensity":4.0})").IsValid());

        auto renderFrames = [&](int n, std::vector<uint8_t>& rgba, int& w, int& h) {
            FrameMetrics fm{};
            for (int i = 0; i < n; ++i) {
                CHECK(srv.GetRenderer()->RenderWorld(srv.World(), nullptr, nullptr, fm));
            }
            CHECK(srv.GetRenderer()->ReadbackRGBA8(rgba, w, h));
        };

        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.Shadow.Enable"))) cv->Set(0, ECVF_SetByCode);
        std::vector<uint8_t> ref_rgba;
        int w = 0, h = 0;
        renderFrames(3, ref_rgba, w, h);
        if (auto* cv = IConsoleManager::Get().FindConsoleVariable(TEXT("r.Shadow.Enable"))) cv->Set(1, ECVF_SetByCode);

        // Two hardware instances: instance 0 moves A (-100, 60, 120) -> B (+100, 60, 120); instance 1 stays stationary at (-100, 220, 120)
        AActor* ism_actor = srv.World()->SpawnActor<AActor>(FTransform::Identity);
        auto* ism = NewObject<UInstancedStaticMeshComponent>(ism_actor);
        ism_actor->SetRootComponent(ism);
        ism->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube")));
        ism->AddInstance(FTransform(FQuat::Identity, FVector(-100.0, 60.0, 120.0), FVector(0.9, 0.9, 0.9)));
        ism->AddInstance(FTransform(FQuat::Identity, FVector(-100.0, 220.0, 120.0), FVector(0.9, 0.9, 0.9)));
        ism->RegisterComponent();

        std::vector<uint8_t> rgba_a;
        renderFrames(8, rgba_a, w, h);
        float ua = 0.f, va = 0.f;
        double ref_a = 0.0, lum_a = 0.0;
        const double drop_a = MaxShadowDropInRect133(ref_rgba, rgba_a, w, h, 0.50f, 0.90f, 0.45f, 0.90f, &ua, &va, &ref_a, &lum_a);
        CHECK(drop_a > 25.0);

        // Move ONLY instance 0 from A (-100, right half) -> B (+100, left half)!
        CHECK(ism->UpdateInstanceTransform(0, FTransform(FQuat::Identity, FVector(100.0, 60.0, 120.0), FVector(0.9, 0.9, 0.9))));
        std::vector<uint8_t> rgba_b;
        renderFrames(8, rgba_b, w, h);

        const double old_a_lum = SamplePatchLuma133(rgba_b, w, h, ua, va, 3);
        CHECK(std::fabs(old_a_lum - ref_a) < 12.0);
        float ub = 0.f, vb = 0.f;
        double ref_b = 0.0, lum_b = 0.0;
        const double drop_b = MaxShadowDropInRect133(ref_rgba, rgba_b, w, h, 0.10f, 0.50f, 0.45f, 0.90f, &ub, &vb, &ref_b, &lum_b);
        CHECK(drop_b > 25.0);

        srv.Shutdown();
    }
}

OOO_TEST(Issue133_DirtyPageBudgetFallbackAndDX12Parity) {
    // 1. Verify FVioVirtualShadowMap::InvalidateRegion + tight page budget preserves unaffected clean cache hits
    //    and evicts overflow dirty pages so shaders fall back cleanly to CSM instead of serving stale depth.
    FVioVirtualShadowMap vsm;
    vsm.UpdateClipmaps(FVector(0.0, 0.0, 100.0), FVector(0.3, -0.2, 0.93).GetSafeNormal());

    const uint32_t total = FVioVirtualShadowMap::kClipmapLevels * FVioVirtualShadowMap::kPagesPerClipmap;
    std::vector<uint32_t> reqs(total, 0u);
    // Request a 6x6 block around center of clipmap 0
    for (uint32_t py = 61u; py < 67u; ++py) {
        for (uint32_t px = 61u; px < 67u; ++px) {
            reqs[FVioVirtualShadowMap::FlatPageIndex(0u, px, py)] = 1u;
        }
    }
    std::vector<FVioVsmDirtyPage> dirty;
    vsm.ProcessPageRequests(reqs, 1u, dirty, 64u);
    CHECK_EQ(dirty.size(), 36u);

    // Steady-state clean cache hit: re-requesting with no invalidation renders ZERO pages!
    vsm.ProcessPageRequests(reqs, 2u, dirty, 64u);
    CHECK_EQ(dirty.size(), 0u);

    // Invalidate a localized caster region near origin (0, 0, 50)
    const uint64_t inv_before = vsm.GetStats().total_invalidations;
    vsm.InvalidateRegion(FBox(FVector(-40.0, -40.0, 0.0), FVector(40.0, 40.0, 100.0)));
    CHECK(vsm.GetStats().total_invalidations > inv_before);

    // Tight budget cap (max_dirty_pages = 1): at most 1 page re-renders, overflow dirty pages are evicted (non-resident),
    // and unaffected corner page (61, 61) remains clean resident!
    vsm.ProcessPageRequests(reqs, 3u, dirty, 1u);
    CHECK(dirty.size() <= 1u);
    const uint32_t corner_entry = vsm.GetPageEntry(0u, 61u, 61u);
    CHECK(FVioVirtualShadowMap::IsPageResident(corner_entry));
    CHECK(!FVioVirtualShadowMap::IsPageDirty(corner_entry));
    // Verify NO requested page is left resident+dirty simultaneously
    for (uint32_t py = 61u; py < 67u; ++py) {
        for (uint32_t px = 61u; px < 67u; ++px) {
            const uint32_t e = vsm.GetPageEntry(0u, px, py);
            CHECK(!(FVioVirtualShadowMap::IsPageResident(e) && FVioVirtualShadowMap::IsPageDirty(e)));
        }
    }

    // 2. Verify Metal & DX12 shaders reject dirty pages (0x00030000u) and DX12 tracks vsm_caster_cache_
    auto readText = [](const char* path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    const std::string mtl_common = readText("src/rhi/metal/shaders/ooo_metal_common.metal");
    const std::string dx12_hlsl  = readText("src/rhi/dx12/shaders/ooo_dx12.hlsl");
    const std::string dx12_inl   = readText("src/rhi/dx12/rhi_dx12_win32.inl");
    CHECK(mtl_common.find("(entry & 0x00030000u) != 0x00010000u") != std::string::npos);
    CHECK(dx12_hlsl.find("(packed & 0x00030000u) != 0x00010000u") != std::string::npos);
    CHECK(dx12_inl.find("vsm_caster_cache_") != std::string::npos);
    CHECK(dx12_inl.find("vsm_.InvalidateRegion(") != std::string::npos);
    CHECK(dx12_inl.find("FVioVirtualShadowMap::IsPageDirty(e)") != std::string::npos);
}
