#include "test_framework.h"
#include "test_platform_helpers.h"

#include "ooovio/asset_importer.h"
#include "ooovio/hot_reload.h"
#include "ooovio/mcp_server.h"
#include "ooovio/renderer.h"
#include "ooovio/rhi.h"
#include "ooovio/rhi_metal.h"
#include "ooovio/rhi_vulkan.h"
#include "ooovio/vio_joints.h"
#include "ooovio/vio_script_jit.h"
#include "ooovio/vio_script_vm.h"
#include "ooovio/vio_usd.h"
#include "ooovio/vio_world_checkpoint.h"

#include "ue/AbilitySystemComponent.h"
#include "ue/Dom/JsonObject.h"
#include "ue/Engine/World.h"
#include "ue/Serialization/JsonSerializer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace ooovio;

static const std::string kWave5ArtifactDir2 = ooovio_test::ArtifactDir();

TSharedPtr<FJsonObject> ParseJsonW5B(const std::string& raw) {
    TSharedPtr<FJsonObject> obj;
    FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(raw)), obj);
    return obj;
}

TSharedPtr<FJsonObject> CallMcpToolW5B(McpServer& srv, const std::string& name, const std::string& args_json = "{}") {
    std::string req = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"" +
                      name + "\",\"arguments\":" + args_json + "}}";
    auto resp = ParseJsonW5B(srv.HandleJsonRpcMessage(req));
    if (!resp.IsValid()) return nullptr;
    const TSharedPtr<FJsonObject>* res = nullptr;
    const TArray<TSharedPtr<FJsonValue>>* content = nullptr;
    if (!resp->TryGetObjectField(TEXT("result"), res) || !res || !res->IsValid()) return nullptr;
    if (!(*res)->TryGetArrayField(TEXT("content"), content) || !content || content->Num() == 0) return nullptr;
    FString txt;
    if (!(*content)[0]->AsObject()->TryGetStringField(TEXT("text"), txt)) return nullptr;
    return ParseJsonW5B(txt.Std());
}

GpuMat4 MulMat4W5B(const GpuMat4& a, const GpuMat4& b) {
    GpuMat4 r{};
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row) {
            float s = 0.f;
            for (int k = 0; k < 4; ++k) s += a.m[k * 4 + row] * b.m[c * 4 + k];
            r.m[c * 4 + row] = s;
        }
    return r;
}

GpuMat4 MakeLookAtW5B(const FVector& eye, const FVector& target) {
    FVector fwd = (target - eye).GetSafeNormal();
    FVector right = FVector::CrossProduct(fwd, FVector(0.0, 0.0, 1.0)).GetSafeNormal();
    FVector up = FVector::CrossProduct(right, fwd).GetSafeNormal();
    GpuMat4 V{};
    V.m[0] = static_cast<float>(right.X); V.m[4] = static_cast<float>(right.Y); V.m[8]  = static_cast<float>(right.Z); V.m[12] = static_cast<float>(-FVector::DotProduct(right, eye));
    V.m[1] = static_cast<float>(up.X);    V.m[5] = static_cast<float>(up.Y);    V.m[9]  = static_cast<float>(up.Z);    V.m[13] = static_cast<float>(-FVector::DotProduct(up, eye));
    V.m[2] = static_cast<float>(fwd.X);   V.m[6] = static_cast<float>(fwd.Y);   V.m[10] = static_cast<float>(fwd.Z);   V.m[14] = static_cast<float>(-FVector::DotProduct(fwd, eye));
    V.m[15] = 1.f;
    return V;
}

GpuMat4 MakePerspW5B(float fov_deg, float aspect, float zn, float zf) {
    const float f = 1.0f / std::tan(fov_deg * 0.5f * 3.14159265f / 180.0f);
    GpuMat4 P{};
    P.m[0] = f / aspect; P.m[5] = f;
    P.m[10] = zf / (zf - zn); P.m[11] = 1.0f;
    P.m[14] = -(zn * zf) / (zf - zn); P.m[15] = 0.0f;
    return P;
}

GpuMat4 InvertMat4W5B(const GpuMat4& M) {
    double a[16], inv[16];
    for (int i = 0; i < 16; ++i) a[i] = static_cast<double>(M.m[i]);
    inv[0] = a[5]*a[10]*a[15] - a[5]*a[11]*a[14] - a[9]*a[6]*a[15] + a[9]*a[7]*a[14] + a[13]*a[6]*a[11] - a[13]*a[7]*a[10];
    inv[4] = -a[4]*a[10]*a[15] + a[4]*a[11]*a[14] + a[8]*a[6]*a[15] - a[8]*a[7]*a[14] - a[12]*a[6]*a[11] + a[12]*a[7]*a[10];
    inv[8] = a[4]*a[9]*a[15] - a[4]*a[11]*a[13] - a[8]*a[5]*a[15] + a[8]*a[7]*a[13] + a[12]*a[5]*a[11] - a[12]*a[7]*a[9];
    inv[12] = -a[4]*a[9]*a[14] + a[4]*a[10]*a[13] + a[8]*a[5]*a[14] - a[8]*a[6]*a[13] - a[12]*a[5]*a[10] + a[12]*a[6]*a[9];
    inv[1] = -a[1]*a[10]*a[15] + a[1]*a[11]*a[14] + a[9]*a[2]*a[15] - a[9]*a[3]*a[14] - a[13]*a[2]*a[11] + a[13]*a[3]*a[10];
    inv[5] = a[0]*a[10]*a[15] - a[0]*a[11]*a[14] - a[8]*a[2]*a[15] + a[8]*a[3]*a[14] + a[12]*a[2]*a[11] - a[12]*a[3]*a[10];
    inv[9] = -a[0]*a[9]*a[15] + a[0]*a[11]*a[13] + a[8]*a[1]*a[15] - a[8]*a[3]*a[13] - a[12]*a[1]*a[11] + a[12]*a[3]*a[9];
    inv[13] = a[0]*a[9]*a[14] - a[0]*a[10]*a[13] - a[8]*a[1]*a[14] + a[8]*a[2]*a[13] + a[12]*a[1]*a[10] - a[12]*a[2]*a[9];
    inv[2] = a[1]*a[6]*a[15] - a[1]*a[7]*a[14] - a[5]*a[2]*a[15] + a[5]*a[3]*a[14] + a[13]*a[2]*a[7] - a[13]*a[3]*a[6];
    inv[6] = -a[0]*a[6]*a[15] + a[0]*a[7]*a[14] + a[4]*a[2]*a[15] - a[4]*a[3]*a[14] - a[12]*a[2]*a[7] + a[12]*a[3]*a[6];
    inv[10] = a[0]*a[5]*a[15] - a[0]*a[7]*a[13] - a[4]*a[1]*a[15] + a[4]*a[3]*a[13] + a[12]*a[1]*a[7] - a[12]*a[3]*a[5];
    inv[14] = -a[0]*a[5]*a[14] + a[0]*a[6]*a[13] + a[4]*a[1]*a[14] - a[4]*a[2]*a[13] - a[12]*a[1]*a[6] + a[12]*a[2]*a[5];
    inv[3] = -a[1]*a[6]*a[11] + a[1]*a[7]*a[10] + a[5]*a[2]*a[11] - a[5]*a[3]*a[10] - a[9]*a[2]*a[7] + a[9]*a[3]*a[6];
    inv[7] = a[0]*a[6]*a[11] - a[0]*a[7]*a[10] - a[4]*a[2]*a[11] + a[4]*a[3]*a[10] + a[8]*a[2]*a[7] - a[8]*a[3]*a[6];
    inv[11] = -a[0]*a[5]*a[11] + a[0]*a[7]*a[9] + a[4]*a[1]*a[11] - a[4]*a[3]*a[9] - a[8]*a[1]*a[7] + a[8]*a[3]*a[5];
    inv[15] = a[0]*a[5]*a[10] - a[0]*a[6]*a[9] - a[4]*a[1]*a[10] + a[4]*a[2]*a[9] + a[8]*a[1]*a[6] - a[8]*a[2]*a[5];
    double det = a[0]*inv[0] + a[1]*inv[4] + a[2]*inv[8] + a[3]*inv[12];
    GpuMat4 out{};
    if (std::fabs(det) < 1e-12) return out;
    for (int i = 0; i < 16; ++i) out.m[i] = static_cast<float>(inv[i] / det);
    return out;
}

GpuMat4 MakeTransformMatW5B(const FVector& pos, const FQuat& rot = FQuat::Identity, const FVector& scl = FVector::OneVector) {
    FVector ax = rot.RotateVector(FVector(scl.X, 0.0, 0.0));
    FVector ay = rot.RotateVector(FVector(0.0, scl.Y, 0.0));
    FVector az = rot.RotateVector(FVector(0.0, 0.0, scl.Z));
    GpuMat4 M{};
    M.m[0] = static_cast<float>(ax.X); M.m[1] = static_cast<float>(ax.Y); M.m[2]  = static_cast<float>(ax.Z); M.m[3] = 0.f;
    M.m[4] = static_cast<float>(ay.X); M.m[5] = static_cast<float>(ay.Y); M.m[6]  = static_cast<float>(ay.Z); M.m[7] = 0.f;
    M.m[8] = static_cast<float>(az.X); M.m[9] = static_cast<float>(az.Y); M.m[10] = static_cast<float>(az.Z); M.m[11] = 0.f;
    M.m[12] = static_cast<float>(pos.X); M.m[13] = static_cast<float>(pos.Y); M.m[14] = static_cast<float>(pos.Z); M.m[15] = 1.f;
    return M;
}

void BuildBoxW5B(std::vector<GpuVertex>& v, std::vector<uint32_t>& idx, float hx, float hy, float hz) {
    v.clear(); idx.clear();
    struct Face { float nx, ny, nz; float p[4][3]; float uv[4][2]; };
    const Face faces[6] = {
        { 0, 0, 1, {{-hx,-hy, hz},{ hx,-hy, hz},{ hx, hy, hz},{-hx, hy, hz}}, {{0,0},{1,0},{1,1},{0,1}}},
        { 0, 0,-1, {{-hx, hy,-hz},{ hx, hy,-hz},{ hx,-hy,-hz},{-hx,-hy,-hz}}, {{0,0},{1,0},{1,1},{0,1}}},
        { 1, 0, 0, {{ hx,-hy,-hz},{ hx, hy,-hz},{ hx, hy, hz},{ hx,-hy, hz}}, {{0,0},{1,0},{1,1},{0,1}}},
        {-1, 0, 0, {{-hx, hy,-hz},{-hx,-hy,-hz},{-hx,-hy, hz},{-hx, hy, hz}}, {{0,0},{1,0},{1,1},{0,1}}},
        { 0, 1, 0, {{ hx, hy,-hz},{-hx, hy,-hz},{-hx, hy, hz},{ hx, hy, hz}}, {{0,0},{1,0},{1,1},{0,1}}},
        { 0,-1, 0, {{-hx,-hy,-hz},{ hx,-hy,-hz},{ hx,-hy, hz},{-hx,-hy, hz}}, {{0,0},{1,0},{1,1},{0,1}}},
    };
    for (int f = 0; f < 6; ++f) {
        uint32_t base = static_cast<uint32_t>(v.size());
        for (int k = 0; k < 4; ++k) {
            GpuVertex gv{};
            gv.pos[0] = faces[f].p[k][0]; gv.pos[1] = faces[f].p[k][1]; gv.pos[2] = faces[f].p[k][2];
            gv.u = faces[f].uv[k][0]; gv.v = faces[f].uv[k][1];
            gv.normal[0] = PackSNorm16(faces[f].nx); gv.normal[1] = PackSNorm16(faces[f].ny); gv.normal[2] = PackSNorm16(faces[f].nz);
            gv.color[0] = 255; gv.color[1] = 255; gv.color[2] = 255; gv.color[3] = 255;
            v.push_back(gv);
        }
        idx.push_back(base + 0); idx.push_back(base + 1); idx.push_back(base + 2);
        idx.push_back(base + 0); idx.push_back(base + 2); idx.push_back(base + 3);
    }
}

} // namespace

// ============================================================================
// Wave 5 Track 5a: GPU R32Uint Semantic Actor-UUID Pick Buffer & 2D BBoxes MCP
// ============================================================================
OOOVIO_TEST(Wave5_Track5a_SemanticActorUuidPickBufferAnd2dBboxesMcp) {
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave5_Track5a_SemanticActorUuidPickBufferAnd2dBboxesMcp");
    McpServer srv;
    McpServerConfig cfg;
    cfg.headless = true; cfg.width = 960; cfg.height = 540;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    std::vector<std::string> spawned_ids;
    const char* specs[4] = {
        "{\"kind\":\"static_mesh\",\"shape\":\"cube\",\"size_cm\":110,\"location\":[220,-240,65],\"color\":[0.9,0.2,0.2,1]}",
        "{\"kind\":\"static_mesh\",\"shape\":\"sphere\",\"size_cm\":120,\"location\":[220,-80,70],\"color\":[0.2,0.85,0.3,1]}",
        "{\"kind\":\"static_mesh\",\"shape\":\"cube\",\"size_cm\":120,\"location\":[220,90,70],\"color\":[0.2,0.45,0.95,1]}",
        "{\"kind\":\"static_mesh\",\"shape\":\"sphere\",\"size_cm\":115,\"location\":[220,250,65],\"color\":[0.95,0.75,0.15,1]}"
    };
    for (int i = 0; i < 4; ++i) {
        auto sp = CallMcpToolW5B(srv, "actor_spawn", specs[i]);
        CHECK(sp.IsValid() && sp->GetBoolField(TEXT("ok")));
        spawned_ids.push_back(sp->GetStringField(TEXT("actor_id")).Std());
    }
    CallMcpToolW5B(srv, "camera_set_view",
        "{\"location\":[-380,0,220],\"look_at\":[220,0,70],\"fov\":55}");

    auto bboxes = CallMcpToolW5B(srv, "render_get_visible_actors_2d_bboxes", "{\"render_first\":true}");
    CHECK(bboxes.IsValid() && bboxes->GetBoolField(TEXT("ok")));
    const TArray<TSharedPtr<FJsonValue>>* arr = nullptr;
    CHECK(bboxes->TryGetArrayField(TEXT("actors"), arr) && arr && arr->Num() >= 4);

    int matched_all = 0;
    for (const auto& av : *arr) {
        auto ao = av->AsObject();
        std::string aid = ao->GetStringField(TEXT("actor_id")).Std();
        if (std::find(spawned_ids.begin(), spawned_ids.end(), aid) == spawned_ids.end()) continue;
        const TArray<TSharedPtr<FJsonValue>>* bb = nullptr;
        CHECK(ao->TryGetArrayField(TEXT("bbox"), bb) && bb && bb->Num() == 4);
        int cx = static_cast<int>(((*bb)[0]->AsNumber() + (*bb)[2]->AsNumber()) * 0.5);
        int cy = static_cast<int>(((*bb)[1]->AsNumber() + (*bb)[3]->AsNumber()) * 0.5);
        auto pk = CallMcpToolW5B(srv, "render_pick_actor_at_pixel",
            "{\"x\":" + std::to_string(cx) + ",\"y\":" + std::to_string(cy) + ",\"render_first\":false}");
        CHECK(pk.IsValid() && pk->GetBoolField(TEXT("hit")));
        CHECK(pk->GetStringField(TEXT("actor_id")).Std() == aid);
        matched_all++;
    }
    CHECK(matched_all == 4);

    const std::string out_png = std::string(kWave5ArtifactDir2) + "/wave5_track5_semantic_segmentation_bboxes.png";
    auto seg = CallMcpToolW5B(srv, "render_capture_segmentation_mask",
        "{\"output_path\":\"" + out_png + "\",\"draw_bboxes\":true,\"render_first\":false}");
    CHECK(seg.IsValid() && seg->GetBoolField(TEXT("ok")));
    std::error_code ec;
    CHECK(fs::is_regular_file(out_png, ec) && fs::file_size(out_png, ec) > 3000u);
}

// ============================================================================
// Wave 5 Track 5b: Deterministic World Checkpointing, Diff, Rollback & Fork
// ============================================================================
OOOVIO_TEST(Wave5_Track5b_DeterministicWorldCheckpointForkAndRollback) {
    UWorld* w = NewObject<UWorld>(nullptr, FName(TEXT("W5CheckpointWorld")));
    AActor* hero = w->SpawnActor<AActor>(FVector(100, 200, 50), FRotator(0, 45, 0));
    hero->SetRootComponent(hero->CreateDefaultSubobject<USceneComponent>(FName(TEXT("Root"))));
    hero->SetActorLocationAndRotation(FVector(100, 200, 50), FRotator(0, 45, 0));
    auto* asc = hero->CreateDefaultSubobject<UAbilitySystemComponent>(FName(TEXT("ASC")));
    asc->SetNumericAttributeBase(FName(TEXT("Health")), 100.0f);

    VioArticulatedWorld phys;
    FVioArticulatedBody bd;
    bd.position = FVector(10, 20, 30);
    bd.linear_velocity = FVector(50, 0, 0);
    Uuid7 bid = phys.AddBody(bd);

    FVioWorldCheckpointManager mgr;
    Uuid7 cp1 = mgr.CaptureCheckpoint(w, &phys, 42u);
    CHECK(cp1.IsValid());

    // Mutate world + GAS + physics
    w->TimeSeconds += 5.0;
    hero->SetActorLocation(FVector(999, -500, 300));
    asc->SetNumericAttributeBase(FName(TEXT("Health")), 15.0f);
    phys.FindBody(bid)->position = FVector(888, 777, 666);

    Uuid7 cp2 = mgr.CaptureCheckpoint(w, &phys, 42u);
    FVioCheckpointDiff diff;
    CHECK(mgr.DiffCheckpoints(cp1, cp2, diff));
    CHECK(diff.actor_deltas.size() == 1u);
    CHECK(diff.actor_deltas[0].position_delta_cm > 500.0);
    CHECK(!diff.actor_deltas[0].changed_attributes.empty());

    // Exact deterministic rollback
    CHECK(mgr.RestoreCheckpoint(cp1, w, &phys));
    CHECK((hero->GetActorLocation() - FVector(100, 200, 50)).Size() < 1e-3);
    CHECK(std::fabs(asc->GetNumericAttribute(FName(TEXT("Health"))) - 100.0f) < 1e-3f);
    CHECK((phys.FindBody(bid)->position - FVector(10, 20, 30)).Size() < 1e-3);

    // Fork into isolated UWorld
    std::unordered_map<Uuid7, Uuid7> id_map;
    UWorld* forked = mgr.ForkWorldFromCheckpoint(cp1, &id_map);
    CHECK(forked != nullptr && forked != w);
    CHECK(forked->Actors.Num() == w->Actors.Num());
    CHECK(id_map.count(hero->ObjectId) == 1u);
}

// ============================================================================
// Wave 5 Track 5c: Parallel Multi-World Batch Simulation (32 Worlds x 50 Steps)
// ============================================================================
OOOVIO_TEST(Wave5_Track5c_ParallelMultiWorldBatchSimulation32Worlds) {
    McpServer srv;
    McpServerConfig cfg;
    cfg.headless = true; cfg.width = 320; cfg.height = 180;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");
    for (int i = 0; i < 4; ++i) {
        CallMcpToolW5B(srv, "actor_spawn",
            "{\"kind\":\"static_mesh\",\"shape\":\"cube\",\"location\":[" + std::to_string(i * 100) + ",0,50]}");
    }

    auto cp_res = CallMcpToolW5B(srv, "world_checkpoint", "{\"rng_seed\":777}");
    CHECK(cp_res.IsValid() && cp_res->GetBoolField(TEXT("ok")));
    std::string cid = cp_res->GetStringField(TEXT("checkpoint_id")).Std();

    auto bres = CallMcpToolW5B(srv, "world_batch_simulate",
        "{\"checkpoint_id\":\"" + cid + "\",\"world_count\":32,\"steps_per_world\":50,\"base_seed\":1337}");
    CHECK(bres.IsValid() && bres->GetBoolField(TEXT("ok")));
    CHECK(static_cast<int>(bres->GetNumberField(TEXT("world_count"))) == 32);
    CHECK(static_cast<int>(bres->GetNumberField(TEXT("total_world_steps"))) == 1600);
    CHECK(bres->GetNumberField(TEXT("world_steps_per_sec")) > 1000.0);

    // Also verify determinism + distinct per-seed outcomes directly on FVioWorldBatchPool
    UWorld* w = NewObject<UWorld>(nullptr, FName(TEXT("W5BatchDirect")));
    AActor* a1 = w->SpawnActor<AActor>(FVector(0, 0, 50), FRotator::ZeroRotator);
    a1->SetRootComponent(a1->CreateDefaultSubobject<USceneComponent>(FName(TEXT("Root"))));
    a1->SetActorLocation(FVector(0, 0, 50));
    AActor* a2 = w->SpawnActor<AActor>(FVector(100, 0, 50), FRotator::ZeroRotator);
    a2->SetRootComponent(a2->CreateDefaultSubobject<USceneComponent>(FName(TEXT("Root"))));
    a2->SetActorLocation(FVector(100, 0, 50));
    FVioWorldCheckpointManager mgr;
    Uuid7 cpid = mgr.CaptureCheckpoint(w, nullptr, 1u);
    FVioBatchRolloutConfig bc;
    bc.world_count = 32; bc.steps_per_world = 50; bc.base_seed = 9001u;
    auto r1 = FVioWorldBatchPool::RunParallelBatch(*mgr.FindCheckpoint(cpid), bc);
    auto r2 = FVioWorldBatchPool::RunParallelBatch(*mgr.FindCheckpoint(cpid), bc);
    CHECK(r1.ok && r2.ok && r1.outcomes.size() == 32u);
    CHECK(std::fabs(r1.outcomes[0].total_displacement_cm - r1.outcomes[1].total_displacement_cm) > 1e-4);
    for (int i = 0; i < 32; ++i) {
        CHECK(std::fabs(r1.outcomes[i].total_displacement_cm - r2.outcomes[i].total_displacement_cm) < 1e-6);
    }
}

// ============================================================================
// Wave 5 Track 6a: Parallel Physics Constraint Island Solver, Sleep & Warm-Start
// ============================================================================
OOOVIO_TEST(Wave5_Track6a_ParallelPhysicsIslandSolverSleepAndWarmStart) {
    CollisionWorld static_bvh;
    {
        std::vector<GpuVertex> fv; std::vector<uint32_t> fi;
        BuildBoxW5B(fv, fi, 2000.f, 2000.f, 20.f);
        std::vector<BVHTriangle> tris;
        for (size_t i = 0; i + 2 < fi.size(); i += 3) {
            BVHTriangle t{};
            std::memcpy(t.v0, fv[fi[i+0]].pos, 12);
            std::memcpy(t.v1, fv[fi[i+1]].pos, 12);
            std::memcpy(t.v2, fv[fi[i+2]].pos, 12);
            tris.push_back(t);
        }
        auto mesh = std::make_shared<BVHMesh>();
        mesh->Build(std::move(tris));
        static_bvh.AddOrUpdateBody(Uuid7::Nil(), mesh, FTransform(FQuat::Identity, FVector(0, 0, -20), FVector::OneVector), true, 0xFFFFFFFFu, nullptr, nullptr);
    }

    VioArticulatedWorld phys;
    phys.SetSleepingEnabled(true);
    std::vector<Uuid7> tower_bodies;
    const double tower_x[4] = {-240.0, -80.0, 80.0, 240.0};
    for (int t = 0; t < 4; ++t) {
        for (int lvl = 0; lvl < 3; ++lvl) {
            FVioArticulatedBody b;
            b.type = VioBodyType::Dynamic;
            b.shape = FVioColliderShape::MakeBox(FVector(25.0, 25.0, 25.0));
            b.position = FVector(tower_x[t], 0.0, 25.0 + lvl * 50.2);
            b.mass = 10.0;
            b.restitution = 0.05;
            b.friction = 0.85;
            b.linear_damping = 0.25;
            b.angular_damping = 0.35;
            b.sleep_delay_s = 0.35;
            tower_bodies.push_back(phys.AddBody(b));
        }
    }

    uint32_t peak_warm_started = 0;
    uint32_t max_islands = 0;
    for (int s = 0; s < 100; ++s) {
        phys.Step(1.0 / 60.0, &static_bvh, 4, 8);
        auto st = phys.GetLastStepStats();
        peak_warm_started = std::max(peak_warm_started, st.warm_started_contacts);
        max_islands = std::max(max_islands, st.total_islands);
    }
    auto settled = phys.GetLastStepStats();
    CHECK(max_islands >= 4u);
    CHECK(peak_warm_started > 0u);
    CHECK(settled.sleeping_islands >= 4u && settled.sleeping_bodies >= 12u);

    // Fire an impactor sphere into Tower 0 -> wakes Tower 0 while Towers 1..3 stay asleep!
    FVioArticulatedBody ball;
    ball.type = VioBodyType::Dynamic;
    ball.shape = FVioColliderShape::MakeSphere(26.0);
    ball.position = FVector(-240.0, -140.0, 85.0);
    ball.linear_velocity = FVector(0.0, 750.0, 15.0);
    ball.mass = 18.0;
    Uuid7 ball_id = phys.AddBody(ball);

    for (int s = 0; s < 25; ++s) phys.Step(1.0 / 60.0, &static_bvh, 4, 8);
    auto post = phys.GetLastStepStats();
    CHECK(post.active_islands >= 1u);
    CHECK(post.sleeping_islands >= 3u);
    CHECK(!phys.FindBody(tower_bodies[1])->is_sleeping);

    // Render live Metal 3 showcase of the multi-island tower collision
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave5_Track6a_ParallelPhysicsIslandSolverSleepAndWarmStart");
    auto rhi = ooovio_test::CreatePlatformTestRHIDevice();
    CHECK(rhi && rhi->Initialize(960, 540, true, nullptr));
    std::vector<GpuVertex> fv, bv; std::vector<uint32_t> fi, bi;
    BuildBoxW5B(fv, fi, 1200.f, 1200.f, 10.f);
    BuildBoxW5B(bv, bi, 25.f, 25.f, 25.f);
    Uuid7 fmid = Uuid7::New(), bmid = Uuid7::New();
    rhi->UploadStaticMesh(fmid, fv.data(), static_cast<uint32_t>(fv.size()), fi.data(), static_cast<uint32_t>(fi.size()), 1);
    rhi->UploadStaticMesh(bmid, bv.data(), static_cast<uint32_t>(bv.size()), bi.data(), static_cast<uint32_t>(bi.size()), 1);

    GpuFrameConstants fc{};
    GpuMat4 V = MakeLookAtW5B(FVector(0.0, -560.0, 230.0), FVector(0.0, 0.0, 70.0));
    GpuMat4 P = MakePerspW5B(52.f, 960.f / 540.f, 5.f, 50000.f);
    fc.view_proj = MulMat4W5B(P, V); fc.inv_view_proj = InvertMat4W5B(fc.view_proj); fc.prev_view_proj = fc.view_proj;
    fc.camera_pos[1] = -560.f; fc.camera_pos[2] = 230.f;
    fc.sun_dir[0] = 0.55f; fc.sun_dir[1] = -0.35f; fc.sun_dir[2] = 0.75f; fc.sun_dir[3] = 3.2f;
    fc.sun_color[0] = 1.f; fc.sun_color[1] = 0.94f; fc.sun_color[2] = 0.86f; fc.sun_color[3] = 1.3f;
    fc.sky_color[0] = 0.35f; fc.sky_color[1] = 0.58f; fc.sky_color[2] = 0.90f;
    fc.scene_tint[0] = 1.f; fc.scene_tint[1] = 1.f; fc.scene_tint[2] = 1.f; fc.scene_tint[3] = 1.f;
    fc.jitter_params[2] = static_cast<float>(1u | 4u);

    std::vector<RenderDrawItem> draws;
    RenderDrawItem fd{}; fd.mesh_id = fmid; fd.uniforms.model = MakeTransformMatW5B(FVector(0, 0, -10));
    fd.uniforms.base_color[0] = 0.35f; fd.uniforms.base_color[1] = 0.38f; fd.uniforms.base_color[2] = 0.42f; fd.uniforms.base_color[3] = 1.f;
    fd.uniforms.material_params[0] = 0.75f;
    draws.push_back(fd);

    for (const auto& [bid, b] : phys.Bodies()) {
        RenderDrawItem d{};
        d.mesh_id = bmid;
        d.uniforms.model = MakeTransformMatW5B(b.position, b.rotation);
        // Awake/impacted bodies glow warm orange-red; sleeping islands cool steel-blue
        if (bid == ball_id) { d.uniforms.base_color[0]=0.95f; d.uniforms.base_color[1]=0.82f; d.uniforms.base_color[2]=0.15f; }
        else if (!b.is_sleeping) { d.uniforms.base_color[0]=0.92f; d.uniforms.base_color[1]=0.30f; d.uniforms.base_color[2]=0.18f; }
        else { d.uniforms.base_color[0]=0.26f; d.uniforms.base_color[1]=0.58f; d.uniforms.base_color[2]=0.88f; }
        d.uniforms.base_color[3] = 1.f;
        d.uniforms.material_params[0] = 0.42f; d.uniforms.material_params[1] = 0.15f;
        draws.push_back(d);
    }
    CHECK(rhi->RenderFrame(fc, draws, {}, nullptr));
    const std::string out_png = std::string(kWave5ArtifactDir2) + "/wave5_track6_parallel_physics_tower_usd.png";
    CHECK(rhi->SaveLastFramePNG(out_png));
}

// ============================================================================
// Wave 5 Track 6b: Clean-Room OpenUSD (.usda) Export & Import Round-Trip
// ============================================================================
OOOVIO_TEST(Wave5_Track6b_OpenUsdAsciiImportExportRoundTrip) {
    McpServer srv;
    McpServerConfig cfg;
    cfg.headless = true; cfg.width = 320; cfg.height = 180;
    CHECK(srv.Initialize(cfg));
    (void)srv.HandleJsonRpcMessage(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{}})");

    CallMcpToolW5B(srv, "actor_spawn",
        "{\"kind\":\"static_mesh\",\"shape\":\"cube\",\"size_cm\":100,\"location\":[150,250,50],\"color\":[0.85,0.25,0.15,1],\"roughness\":0.3,\"metallic\":0.8}");
    CallMcpToolW5B(srv, "actor_spawn",
        "{\"kind\":\"point_light\",\"location\":[0,100,220],\"intensity\":4500,\"radius\":600,\"color\":[1,0.9,0.7,1]}");

    const std::string usda_path = ooovio_test::TempFilePath("ooovio_w5_roundtrip.usda");
    auto exp = CallMcpToolW5B(srv, "world_export_usd", "{\"output_path\":\"" + usda_path + "\"}");
    CHECK(exp.IsValid() && exp->GetBoolField(TEXT("ok")));
    CHECK(exp->GetNumberField(TEXT("bytes")) > 500.0);

    FImportedSceneResult imported;
    FUsdSceneMetadata meta;
    CHECK(ImportUsdAsciiFile(usda_path, imported, &meta));
    CHECK(imported.ok && imported.static_meshes.size() >= 2u);
    CHECK(imported.materials.size() >= 2u);
    CHECK(meta.lights.size() >= 2u); // default sun + spawned point light
    CHECK(meta.cameras.size() >= 1u);

    // Verify generic ImportMeshFile dispatcher also accepts .usda
    FImportedSceneResult disp;
    CHECK(ImportMeshFile(usda_path, disp));
    CHECK(disp.ok && disp.static_meshes.size() == imported.static_meshes.size());

    std::error_code ec;
    fs::remove(usda_path, ec);
}

// ============================================================================
// Wave 5 Track 7a: Register-Based Optimizing Kismet Compiler Parity & Speedup
// ============================================================================
OOOVIO_TEST(Wave5_Track7a_RegisterKismetOptimizingCompilerParityAndSpeedup) {
    // Build Kismet function:
    //   local[0] = N (arg 0)
    //   local[1] = (10 + 20) * 3 + 0   (constant-foldable -> 90!)
    //   local[2] = 0                   (loop counter i)
    //   loop: if (!(i < N)) goto done;
    //         local[1] = local[1] + i;
    //         i = i + 1;
    //         goto loop;
    //   done: return local[1];
    FVioScriptBytecodeBuilder b;
    b.EmitIntConst(10).EmitIntConst(20).EmitAdd()
     .EmitIntConst(3).EmitMul()
     .EmitIntConst(0).EmitAdd()
     .EmitStoreLocal(1);
    b.EmitIntConst(0).EmitStoreLocal(2);
    const uint32_t loop_pc = b.CurrentOffset();
    b.EmitLoadLocal(2).EmitLoadLocal(0).EmitLess();
    const uint32_t exit_jump = b.EmitJumpIfNot();
    b.EmitLoadLocal(1).EmitLoadLocal(2).EmitAdd().EmitStoreLocal(1);
    b.EmitLoadLocal(2).EmitIntConst(1).EmitAdd().EmitStoreLocal(2);
    b.EmitJump(loop_pc);
    b.PatchJump(exit_jump);
    b.EmitLoadLocal(1).EmitReturn();

    TArray<uint8> code = b.Build();
    FVioRegProgram prog;
    CHECK(FVioScriptOptimizer::CompileToRegisters(code.GetData(), static_cast<size_t>(code.Num()), prog));
    CHECK(prog.folded_constants >= 3u);
    CHECK(prog.optimized_ops < prog.original_ops);

    UFunction fn;
    fn.Name = FName(TEXT("W5JitSumLoop"));
    fn.Script = code;

    auto& vm = VioScriptVM::Get();
    vm.ResetJitStats();
    const int64_t N = 2000;
    const int64_t expected = 90 + (N * (N - 1)) / 2;

    // 1. Stack interpreter benchmark (60 runs)
    vm.SetJitEnabled(false);
    FVioScriptValue rv_interp;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < 60; ++r) {
        CHECK(vm.ExecuteFunction(nullptr, &fn, &rv_interp, {FVioScriptValue::MakeInt(N)}));
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    const double interp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    CHECK(rv_interp.AsInt() == expected);

    // 2. Register JIT benchmark (60 runs)
    vm.SetJitEnabled(true);
    FVioScriptValue rv_jit;
    auto t2 = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < 60; ++r) {
        CHECK(vm.ExecuteFunction(nullptr, &fn, &rv_jit, {FVioScriptValue::MakeInt(N)}));
    }
    auto t3 = std::chrono::high_resolution_clock::now();
    const double jit_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    CHECK(rv_jit.AsInt() == expected);

    auto stats = vm.GetJitStats();
    CHECK(stats.compiled_functions >= 1u);
    CHECK(stats.jit_executions == 60u);
    CHECK(stats.folded_constants >= 3u);
    CHECK(jit_ms < interp_ms);
}

// ============================================================================
// Wave 5 Track 7b: Native macOS kqueue Watcher & Atomic Rollback on Compile Error
// ============================================================================
OOOVIO_TEST(Wave5_Track7b_KqueueLiveFileWatcherAndAtomicRollbackHotReload) {
    const std::string test_shader = ooovio_test::TempFilePath("ooovio_w5_kqueue_test.metal");
    {
        std::ofstream f(test_shader, std::ios::trunc);
        f << "// v1 shader\n";
    }

    FVioHotReloader hr;
    CHECK(hr.WatchFile(test_shader));
#if defined(__APPLE__) || defined(_WIN32)
    CHECK(hr.EnableKernelWatcher(true));
    CHECK(hr.IsKernelWatcherActive());
#endif

    std::thread writer([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        std::ofstream f(test_shader, std::ios::trunc);
        f << "// v2 updated shader content\n";
        f.flush();
    });
    auto res = hr.WaitForEvents(2000, nullptr);
    writer.join();
    CHECK(res.events.size() == 1u);
    if (!res.events.empty()) {
        CHECK(res.events[0].kind == EHotReloadFileKind::Shader);
        CHECK(!res.events[0].blake3_hex.empty());
    }
    hr.Clear();

    // Test atomic rollback when a project module fails to compile
    const fs::path broken_dir = ooovio_test::TempFilePath("ooovio_w5_broken_proj");
    std::error_code ec;
    fs::remove_all(broken_dir, ec);
    fs::create_directories(broken_dir / "Source" / "BrokenMod", ec);
    {
        std::ofstream up(broken_dir / "BrokenProj.uproject");
        up << "{\"FileVersion\":3,\"Modules\":[{\"Name\":\"BrokenMod\",\"Type\":\"Runtime\"}]}\n";
        std::ofstream cpp(broken_dir / "Source" / "BrokenMod" / "Broken.cpp");
        cpp << "THIS IS INTENTIONALLY INVALID C++ SYNTAX $$$$;\n";
    }

    UWorld* w = NewObject<UWorld>(nullptr, FName(TEXT("W5RollbackWorld")));
    AActor* act = w->SpawnActor<AActor>(FVector(123.0, 456.0, 789.0), FRotator(10.0, 20.0, 30.0));
    act->SetRootComponent(act->CreateDefaultSubobject<USceneComponent>(FName(TEXT("Root"))));
    act->SetActorLocationAndRotation(FVector(123.0, 456.0, 789.0), FRotator(10.0, 20.0, 30.0));
    FVioModuleHotReloader mhr;
    auto rep = mhr.ReloadProjectModule((broken_dir / "BrokenProj.uproject").string(), w);
    CHECK(!rep.ok);
    CHECK(rep.rolled_back);
    CHECK(rep.restored_actors >= 1u);
    CHECK((act->GetActorLocation() - FVector(123.0, 456.0, 789.0)).Size() < 1e-3);

    fs::remove(test_shader, ec);
    fs::remove_all(broken_dir, ec);
}

// ============================================================================
// Wave 5 Track 8: Live Vulkan 1.3 Pick, Per-Object Velocity & Ocean Compute Parity
// ============================================================================
OOOVIO_TEST(Wave5_Track8_Vulkan13PickVelocityAndOceanComputeParity) {
    OOOVIO_SKIP_IF_NO_VULKAN_GPU("Wave5_Track8_Vulkan13PickVelocityAndOceanComputeParity");
    OOOVIO_SKIP_IF_NO_PLATFORM_GPU("Wave5_Track8_Vulkan13PickVelocityAndOceanComputeParity");
    auto mtl = ooovio_test::CreatePlatformTestRHIDevice();
    auto vk = CreateVulkanRHIDevice();
    const int W = 640, H = 360;
    CHECK(mtl && mtl->Initialize(W, H, true, nullptr));
    CHECK(vk && vk->Initialize(W, H, true, nullptr));
    CHECK(GetVulkanRuntimeStats(vk.get()).hardware_active);

    std::vector<GpuVertex> fv, cv, pv;
    std::vector<uint32_t> fi, ci, pi;
    BuildBoxW5B(fv, fi, 900.f, 900.f, 10.f);
    BuildBoxW5B(cv, ci, 75.f, 75.f, 75.f);
    BuildBoxW5B(pv, pi, 45.f, 45.f, 150.f);
    Uuid7 fid = Uuid7::New(), cid = Uuid7::New(), pid = Uuid7::New();
    for (IRHIDevice* dev : {mtl.get(), vk.get()}) {
        CHECK(dev->UploadStaticMesh(fid, fv.data(), static_cast<uint32_t>(fv.size()), fi.data(), static_cast<uint32_t>(fi.size()), 1));
        CHECK(dev->UploadStaticMesh(cid, cv.data(), static_cast<uint32_t>(cv.size()), ci.data(), static_cast<uint32_t>(ci.size()), 1));
        CHECK(dev->UploadStaticMesh(pid, pv.data(), static_cast<uint32_t>(pv.size()), pi.data(), static_cast<uint32_t>(pi.size()), 1));
    }

    GpuFrameConstants fc{};
    GpuMat4 V = MakeLookAtW5B(FVector(-480.0, -240.0, 210.0), FVector(0.0, 0.0, 75.0));
    GpuMat4 P = MakePerspW5B(52.f, static_cast<float>(W) / static_cast<float>(H), 5.f, 50000.f);
    fc.view_proj = MulMat4W5B(P, V); fc.inv_view_proj = InvertMat4W5B(fc.view_proj); fc.prev_view_proj = fc.view_proj;
    fc.camera_pos[0] = -480.f; fc.camera_pos[1] = -240.f; fc.camera_pos[2] = 210.f;
    fc.sun_dir[0] = 0.55f; fc.sun_dir[1] = 0.35f; fc.sun_dir[2] = 0.75f; fc.sun_dir[3] = 3.0f;
    fc.sun_color[0] = 1.f; fc.sun_color[1] = 0.94f; fc.sun_color[2] = 0.86f; fc.sun_color[3] = 1.2f;
    fc.sky_color[0] = 0.30f; fc.sky_color[1] = 0.54f; fc.sky_color[2] = 0.88f;
    fc.scene_tint[0] = 1.f; fc.scene_tint[1] = 1.f; fc.scene_tint[2] = 1.f; fc.scene_tint[3] = 1.f;
    fc.jitter_params[2] = static_cast<float>(1u | 4u);

    GpuMat4 mf = MakeTransformMatW5B(FVector(0, 0, -10));
    GpuMat4 mc_prev = MakeTransformMatW5B(FVector(0, -30, 75));
    GpuMat4 mc_curr = MakeTransformMatW5B(FVector(0, 35, 75));
    GpuMat4 mp = MakeTransformMatW5B(FVector(140, -150, 150));

    std::vector<RenderDrawItem> draws(3);
    draws[0].mesh_id = fid; draws[0].actor_pick_id = 101u;
    draws[0].vertex_count = static_cast<uint32_t>(fv.size()); draws[0].index_count = static_cast<uint32_t>(fi.size());
    draws[0].uniforms.model = mf; draws[0].prev_model = mf; draws[0].has_prev_model = true;
    draws[0].uniforms.base_color[0]=0.38f; draws[0].uniforms.base_color[1]=0.40f; draws[0].uniforms.base_color[2]=0.44f; draws[0].uniforms.base_color[3]=1.f;
    draws[0].uniforms.material_params[0]=0.7f;

    draws[1].mesh_id = cid; draws[1].actor_pick_id = 202u;
    draws[1].vertex_count = static_cast<uint32_t>(cv.size()); draws[1].index_count = static_cast<uint32_t>(ci.size());
    draws[1].uniforms.model = mc_curr; draws[1].prev_model = mc_prev; draws[1].has_prev_model = true;
    draws[1].uniforms.base_color[0]=0.92f; draws[1].uniforms.base_color[1]=0.22f; draws[1].uniforms.base_color[2]=0.18f; draws[1].uniforms.base_color[3]=1.f;
    draws[1].uniforms.material_params[0]=0.35f;

    draws[2].mesh_id = pid; draws[2].actor_pick_id = 303u;
    draws[2].vertex_count = static_cast<uint32_t>(pv.size()); draws[2].index_count = static_cast<uint32_t>(pi.size());
    draws[2].uniforms.model = mp; draws[2].prev_model = mp; draws[2].has_prev_model = true;
    draws[2].uniforms.base_color[0]=0.20f; draws[2].uniforms.base_color[1]=0.68f; draws[2].uniforms.base_color[2]=0.92f; draws[2].uniforms.base_color[3]=1.f;
    draws[2].uniforms.material_params[0]=0.45f;

    CHECK(mtl->RenderFrame(fc, draws, {}, nullptr));
    CHECK(vk->RenderFrame(fc, draws, {}, nullptr));
    if (GetVulkanRuntimeStats(vk.get()).spirv_modules_compiled == 0u) {
        std::printf("  [Wave5_Track8] glslangValidator absent on host; skipping live Vulkan SPIR-V assertions\n");
        return;
    }
    CHECK(GetVulkanRuntimeStats(vk.get()).pick_vel_passes >= 1u);

    // 1. Compare Vulkan 1.3 vs Metal 3 R32Uint Actor Pick IDs
    std::vector<uint32_t> mtl_pick, vk_pick;
    int mw = 0, mh = 0, vw = 0, vh = 0;
    CHECK(mtl->ReadbackActorPickIds(mtl_pick, mw, mh));
    CHECK(vk->ReadbackActorPickIds(vk_pick, vw, vh));
    CHECK(mw == W && mh == H && vw == W && vh == H);
    size_t exact_matches = 0;
    int vk_c101 = 0, vk_c202 = 0, vk_c303 = 0;
    for (size_t i = 0; i < mtl_pick.size(); ++i) {
        if (mtl_pick[i] == vk_pick[i]) exact_matches++;
        if (vk_pick[i] == 101u) vk_c101++;
        if (vk_pick[i] == 202u) vk_c202++;
        if (vk_pick[i] == 303u) vk_c303++;
    }
    const double pick_match_ratio = static_cast<double>(exact_matches) / static_cast<double>(mtl_pick.size());
    CHECK(vk_c101 > 1000 && vk_c202 > 500 && vk_c303 > 500);
    CHECK(pick_match_ratio > 0.95);

    // 2. Compare Vulkan 1.3 vs Metal 3 RG16F Per-Object Velocity Buffer
    std::vector<float> mtl_vel, vk_vel;
    CHECK(mtl->ReadbackVelocityBufferRG16F(mtl_vel, mw, mh));
    CHECK(vk->ReadbackVelocityBufferRG16F(vk_vel, vw, vh));
    double vk_mov = 0.0, vk_stat = 0.0, vel_diff_sum = 0.0;
    int n_mov = 0, n_stat = 0;
    for (size_t i = 0; i < vk_pick.size(); ++i) {
        double vmag = std::hypot(vk_vel[i*2], vk_vel[i*2+1]);
        if (vk_pick[i] == 202u && mtl_pick[i] == 202u) {
            vk_mov += vmag;
            vel_diff_sum += std::hypot(vk_vel[i*2] - mtl_vel[i*2], vk_vel[i*2+1] - mtl_vel[i*2+1]);
            n_mov++;
        } else if (vk_pick[i] == 101u) {
            vk_stat += vmag; n_stat++;
        }
    }
    CHECK(n_mov > 500 && n_stat > 1000);
    CHECK((vk_mov / n_mov) > 0.01);
    CHECK((vk_stat / n_stat) < 0.002);
    CHECK((vel_diff_sum / n_mov) < 0.005);

    // 3. Compare live GPU Compute Ocean Wave Synthesis (Vulkan 1.3 vs Metal 3)
    GpuOceanComputeParams op{};
    op.grid_size = 64u; op.patch_size_cm = 4000.f; op.wind_speed_mps = 15.f;
    op.time_s = 3.7f; op.wind_dir[0] = 0.8f; op.wind_dir[1] = 0.6f;
    op.choppiness = 1.2f; op.foam_threshold = 0.35f;
    std::vector<float> mtl_oc, vk_oc;
    CHECK(mtl->StepOceanWaveComputeGpu(op, mtl_oc));
    CHECK(vk->StepOceanWaveComputeGpu(op, vk_oc));
    CHECK(GetVulkanRuntimeStats(vk.get()).ocean_compute_dispatches >= 1u);
    CHECK(mtl_oc.size() == vk_oc.size() && mtl_oc.size() == 64u * 64u * 4u);
    float max_err = 0.f;
    for (size_t i = 0; i < mtl_oc.size(); ++i) max_err = std::max(max_err, std::fabs(mtl_oc[i] - vk_oc[i]));
    CHECK(max_err < 1e-3f);

    const std::string out_png = std::string(kWave5ArtifactDir2) + "/wave5_track8_vulkan13_pick_vel_parity.png";
    CHECK(vk->SaveLastFramePNG(out_png));
}
